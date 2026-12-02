/*********************************************************************************************************************** 
*
* @author: Nges Brian, Njungle 
*
* MIT License
* Copyright (c) 2025 Secure, Trusted and Assured Microelectronics, Arizona State University

* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:

* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.

* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
********************************************************************************************************************/


/**
 * LeNet-5 standard batch pipeline on MNIST: any number of images (--test-size).
 *
 * The images run in groups of 16 (one channel of 16 images of 28 x 28 per input ciphertext). The convolutions of a group
 * are those of LeNet5N16; their output is 16 ciphertexts (one per channel) holding the 4 x 4 pixels of image b in slots
 * b * 16 ... b * 16 + 15, so one group fills 256 slots. The accumulator merges the groups into the free slots, so a
 * ciphertext holds 64 groups (1024 images) and the fully connected layers run once for all of them: they are packed linear
 * layers (he_batch_linear_packed) on blocks of 16 slots, one block per image, and their cost does not grow with the images
 * of the pipeline. Larger sets run one pipeline after the other; the last group is completed with blank images.
 */

#include <iostream>

#include "fheon/core/HEController.h"
#include "fheon/inference/ANNController.h"
#include "fheon/inference/StandardBatchController.h"
#include "ReluScales.h"

#ifndef DEFAULT_TEST_SIZE
#define DEFAULT_TEST_SIZE 64
#endif

#ifndef INDEX_VALUE
#define INDEX_VALUE 0
#endif
using namespace fheon;

using namespace std;

CryptoContext<DCRTPoly> context;
HEController fheonHEController(context);
using BatchController = StandardBatchController;

/** bootstrapping iterations: without a precision the second one corrects nothing */
const int bootstrapIterations = 1;
/** degree of the ReLU approximation of the standard batch models */
const int reluDegree = 59;
const int kernelWidth = 5;
const int poolSize = 2;
/** widths of the images through the convolutions (valid 5 x 5 convolutions, 2 x 2 average pooling) and their channels */
const vector<int> imgWidth = {28, 24, 12, 8, 4};
const vector<int> channels = {1, 6, 16};
/** fully connected layers: 16 x 4 x 4 = 256 inputs, then 120, 84 and 10 outputs */
const vector<int> fcSizes = {256, 120, 84, 10};
/** slots of an image after the convolutions (its 4 x 4 pixels in a channel), also the block of the packed linear layers */
const int blockSize = 16;
/** images per group: one input ciphertext */
int groupSize = 16;  /** times the slot scale of the security level */
int numSlots = 1 << 14;
bool firstEncryption = true;

struct ConvWeights {
    vector<vector<vector<vector<vector<double>>>>> conv1Kernel, conv2Kernel;
    vector<vector<double>> conv1Bias, conv2Bias;
};

vector<Ctext> relu_all(BatchController &batchController, vector<Ctext> &encryptedInputs, int usedSlots, double scale);
vector<Ctext> convolutions(BatchController &batchController, ConvWeights &weights, unsigned char** mnistData, int firstImage, int endImage);
vector<Ctext> pipeline_convolutions(BatchController &batchController, ConvWeights &weights, unsigned char** mnistData, int firstImage,
                                    int numGroups, int endImage);
vector<Ctext> linear_layer(BatchController &batchController, vector<Ctext> &encryptedInputs, const string &layer, int outputs, int inputs);

int main(int argc, char *argv[]) {
    weights_folder = utils::root_path("weights/lenet5/");
    predictions_file = utils::root_path("runtime/results/lenet5/fhepipelinepredictions.txt");
    auto runtime_config = parse_runtime_args(argc, argv, DEFAULT_TEST_SIZE, INDEX_VALUE);
    int index_value = runtime_config.index_value;
    if (runtime_config.test_size < 1) {
        cerr << "The test size must be at least 1 image." << endl;
        return 1;
    }
    int numImages = runtime_config.test_size;

    auto begin_time = startTime();
    printWelcomeMessage();
    bool loadContext = runtime_config.load_context;
    HEController::HEConfig heinitConfig;
    /** one channel of 16 images per ciphertext: 16 x 28 x 28 = 12544 values need 2^14 slots */
    heinitConfig.ringDim = 15;
    heinitConfig.numSlots = 14;
    heinitConfig.mlevelBootstrap = 12;
    heinitConfig.dcrtBits = 46;
    heinitConfig.firstMod = 50;
    heinitConfig.numDigits = 3;
    heinitConfig.levelBudget = {4, 4};
    heinitConfig.serialize = true;
    /** bootstrapping for the full ciphertexts only, generated with the rotation keys; no EvalSum keys (not used) */
    heinitConfig.contextBootstrapKeys = false;
    heinitConfig.contextSumKeys = false;
    if (!runtime_config.keys_folder.empty()) {
        heinitConfig.keysFolder = runtime_config.keys_folder;
    }
    /** at a standard security level the ring OpenFHE picks holds more slots than numSlots: pack them all */
    heinitConfig.fillSlots = true;
    fheonHEController.load_context(heinitConfig, loadContext);
    /** slotScale: 1 at the performance-efficient level, the factor of the slots at a standard level: every ciphertext then
     *  packs slotScale times more images (the groups and the pipeline follow it) */
    const int slotScale = fheonHEController.slot_scale(heinitConfig.numSlots);
    heinitConfig.numSlots += static_cast<int>(log2(slotScale));
    groupSize *= slotScale;
    numSlots = 1 << heinitConfig.numSlots;
    if (slotScale > 1) {
        cout << "Security level packing: " << slotScale << "x the images per ciphertext (" << numSlots << " slots)" << endl;
    }
    context = fheonHEController.getContext();
    BatchController batchController(context);
    printDuration(begin_time, loadContext ? "Context Loaded" : "Context Generated and Keys Serialization", false);

    /** a group fills groupSize * blockSize slots after the convolutions: numSlots / that groups make a pipeline */
    int regionSlots = groupSize * blockSize;
    int groupsPerPipeline = numSlots / regionSlots;
    int numGroups = num_batches(numImages, groupSize);
    int numPipelines = (numGroups + groupsPerPipeline - 1) / groupsPerPipeline;
    cout << "---------------------------------LENET5 STANDARD PIPELINE------------- " << numImages << " images (" << numPipelines
         << " pipeline(s) of up to " << groupsPerPipeline * groupSize << ", groups of " << groupSize << ") --------------------------" << endl;

    /*********************************************** Key Generation (one file) *********************************************************/
    auto begin_rotkeygen_time = startTime();
    vector<vector<int>> rotkeys;
    rotkeys.push_back(batchController.generate_convolution_batch_rotation_positions(groupSize, imgWidth[0], kernelWidth, 0, 1));
    rotkeys.push_back(batchController.generate_avgpool_batch_optimized_rotation_positions(groupSize, imgWidth[1], poolSize, poolSize, false));
    rotkeys.push_back(batchController.generate_convolution_batch_rotation_positions(groupSize, imgWidth[2], kernelWidth, 0, 1));
    rotkeys.push_back(batchController.generate_avgpool_batch_optimized_rotation_positions(groupSize, imgWidth[3], poolSize, poolSize, false));
    rotkeys.push_back({-regionSlots});  /** accumulator: one group further */
    rotkeys.push_back(batchController.generate_batch_linear_packed_rotation_positions(blockSize, blockSize));
    vector<int> rotation_positions = serialize_rotation_keys(rotkeys);
    cout << "This is the rotation positions (" << rotation_positions.size() << "): " << rotation_positions << endl;
    fheonHEController.generate_bootstrapping_and_rotation_keys(rotation_positions, heinitConfig.numSlots, "rotation_keys.bin", true, false);
    printDuration(begin_rotkeygen_time, "Rotation KeyGen Time", false);

    /*********************************************** Weights of the convolutions *******************************************************/
    auto wloading_time = startTime();
    ConvWeights weights;
    weights.conv1Kernel = load_batch_weights(weights_folder + "conv1_weight.csv", channels[1], channels[0], groupSize, kernelWidth, kernelWidth);
    weights.conv1Bias = load_batch_bias(weights_folder + "conv1_bias.csv", channels[1], groupSize, imgWidth[1] * imgWidth[1]);
    weights.conv2Kernel = load_batch_weights(weights_folder + "conv2_weight.csv", channels[2], channels[1], groupSize, kernelWidth, kernelWidth);
    weights.conv2Bias = load_batch_bias(weights_folder + "conv2_bias.csv", channels[2], groupSize, imgWidth[3] * imgWidth[3]);
    printDuration(wloading_time, "Weights Loading Time", false);

    /*********************************************** Images and pipelines **************************************************************/
    int imageSize = imgWidth[0] * imgWidth[0];
    int endImage = index_value + numImages;
    int imagesRead = endImage;
    unsigned char** mnistData = read_mnist_images(mnistPath, imagesRead, imageSize);

    vector<int> predictions;
    auto inference_time = startTime();
    for (int p = 0; p < numPipelines; p++) {
        auto pipeline_time = startTime();
        int pipelineGroups = std::min(groupsPerPipeline, numGroups - p * groupsPerPipeline);
        int pipelineFirst = index_value + p * groupsPerPipeline * groupSize;
        int pipelineImages = std::min(pipelineGroups * groupSize, endImage - pipelineFirst);
        cout << endl << "=============== Pipeline " << p+1 << "/" << numPipelines << ": images " << pipelineFirst+1 << " - "
             << pipelineFirst+pipelineImages << " (" << pipelineGroups << " groups of " << groupSize << ") ===============" << endl;

        auto features = pipeline_convolutions(batchController, weights, mnistData, pipelineFirst, pipelineGroups, endImage);
        printModelLayer("Layer", 3);
        auto fcData = linear_layer(batchController, features, "fc1", fcSizes[1], fcSizes[0]);
        fcData = fheonHEController.batch_bootstrap_function(fcData, fcData.size(), bootstrapIterations);
        fcData = relu_all(batchController, fcData, pipelineGroups * regionSlots, relu_scales::lenet5_scale("fc1"));
        printModelLayer("Layer", 4);
        fcData = linear_layer(batchController, fcData, "fc2", fcSizes[2], fcSizes[1]);
        fcData = fheonHEController.batch_bootstrap_function(fcData, fcData.size(), bootstrapIterations);
        fcData = relu_all(batchController, fcData, pipelineGroups * regionSlots, relu_scales::lenet5_scale("fc2"));
        printModelLayer("Layer", 5);
        fcData = linear_layer(batchController, fcData, "fc3", fcSizes[3], fcSizes[2]);

        string pipelineMessage = "Pipeline " + to_string(p+1) + " (" + to_string(pipelineImages) + " images) -- Run Time for Images "
                                 + to_string(pipelineFirst + 1) + " - " + to_string(pipelineFirst + pipelineImages);
        printDuration(pipeline_time, pipelineMessage, false);

        /** logit k of image i of the pipeline: slot i * blockSize + k of the single output chunk */
        auto logits = fheonHEController.decrypt_data(fcData[0], numSlots)->GetRealPackedValue();
        auto labels = report_batch_predictions(pipelineFirst, pipelineImages, fcSizes[3], [&](int img, int k) {
            return logits[img * blockSize + k];
        }, predictions_file);
        predictions.insert(predictions.end(), labels.begin(), labels.end());
    }
    string infereMessage = "Batch Size (" + to_string(numImages) + ") -- Total Run Time for Images " + to_string(index_value + 1) + " - "
                           + to_string(index_value + numImages);
    printDuration(inference_time, infereMessage, false);
    cout << "Batch Predictions: " << predictions << endl;
    printBatchDurations(numImages);
    cout << "All predicted results printed to File." << endl;
    clear_mnist_images(mnistData, imagesRead);
    return 0;
}

/**
 * The convolutions of numGroups groups from firstImage on, merged by the accumulator: group t ends in slots
 * t * regionSlots ... of every channel. The groups run from the last one down, so the accumulator moves one group further
 * (rotation -regionSlots) before adding the next group: one rotation key for any number of groups.
 */
vector<Ctext> pipeline_convolutions(BatchController &batchController, ConvWeights &weights, unsigned char** mnistData, int firstImage,
                                    int numGroups, int endImage) {
    int regionSlots = groupSize * blockSize;
    vector<Ctext> accumulator;
    Ptext cleaningMask;
    for (int t = numGroups - 1; t >= 0; t--) {
        auto part = convolutions(batchController, weights, mnistData, firstImage + t * groupSize, endImage);
        auto start_time = startTime();
        if (!cleaningMask) {
            vector<double> cleaningValues = generate_mixed_mask(regionSlots, numSlots);
            cleaningMask = context->MakeCKKSPackedPlaintext(cleaningValues, 1, part[0]->GetLevel());
        }
        if (accumulator.empty()) accumulator.resize(part.size());
        for (size_t ch = 0; ch < part.size(); ch++) {
            Ctext cleaned = context->EvalMult(part[ch], cleaningMask);
            accumulator[ch] = accumulator[ch] ? context->EvalAdd(context->EvalRotate(accumulator[ch], -regionSlots), cleaned) : cleaned;
        }
        printTiming("Accumulator merged group " + to_string(t + 1) + "...", "Acc", start_time);
    }
    return accumulator;
}

/** the convolutions of LeNet-5 on the group of groupSize images from firstImage on (blank images past endImage) */
vector<Ctext> convolutions(BatchController &batchController, ConvWeights &weights, unsigned char** mnistData, int firstImage, int endImage) {
    int imageSize = imgWidth[0] * imgWidth[0];
    vector<unsigned char> batchBuffer(groupSize * imageSize, 0);
    for (int b = 0; b < groupSize && firstImage + b < endImage; b++) {
        std::copy(mnistData[firstImage + b], mnistData[firstImage + b] + imageSize, batchBuffer.begin() + b * imageSize);
    }
    vector<double> readImage = read_multi_mnist_images(batchBuffer.data(), groupSize, imageSize);
    /** the timers start with the first encryption of the run */
    vector<Ctext> convData = {fheonHEController.encrypt_input(readImage, firstEncryption)};
    firstEncryption = false;
    int groupImages = std::min(groupSize, endImage - firstImage);
    cout << endl << firstImage+1 << " to " << firstImage+groupImages << " - images Read, Normalized and Encrypt"
         << (groupImages < groupSize ? " (completed with " + to_string(groupSize - groupImages) + " blank images)" : "") << endl;

    printModelLayer("Layer", 1);
    convData = batchController.he_batch_convolution(fheonHEController, convData, weights.conv1Kernel, weights.conv1Bias, groupSize,
                                                    imgWidth[0], channels[0], channels[1], kernelWidth, 0, 1);
    convData = relu_all(batchController, convData, groupSize * imgWidth[1] * imgWidth[1], relu_scales::lenet5_scale("conv1"));
    convData = batchController.he_optimzed_batch_avgPool(convData, groupSize, imgWidth[1], channels[1], poolSize, poolSize);

    printModelLayer("Layer", 2);
    convData = batchController.he_batch_convolution(fheonHEController, convData, weights.conv2Kernel, weights.conv2Bias, groupSize,
                                                    imgWidth[2], channels[1], channels[2], kernelWidth, 0, 1);
    convData = fheonHEController.batch_bootstrap_function(convData, channels[2], bootstrapIterations);
    convData = relu_all(batchController, convData, groupSize * imgWidth[3] * imgWidth[3], relu_scales::lenet5_scale("conv2"));
    convData = fheonHEController.batch_bootstrap_function(convData, channels[2], bootstrapIterations);
    return batchController.he_optimzed_batch_avgPool(convData, groupSize, imgWidth[3], channels[2], poolSize, poolSize);
}

vector<Ctext> relu_all(BatchController &batchController, vector<Ctext> &encryptedInputs, int usedSlots, double scale) {
    /** the fixed bound of the layer (ReluScales.h) for every ciphertext */
    auto scalingVals = relu_scales::channel_scales(encryptedInputs.size(), scale);
    return batchController.he_batch_relu(encryptedInputs, scalingVals, encryptedInputs.size(), usedSlots, reluDegree);
}

/**
 * A fully connected layer of the pipeline (packed linear layer): input j of an image is in slot j % 16 of its block in
 * ciphertext j / 16 (the channels of the last pooling, then the output chunks of the previous layer), output k in slot
 * k % 16 of chunk k / 16.
 */
vector<Ctext> linear_layer(BatchController &batchController, vector<Ctext> &encryptedInputs, const string &layer, int outputs, int inputs) {
    /** the packed linear layer needs two levels: bootstrap only when they are not available */
    if (encryptedInputs[0]->GetElements()[0].GetNumOfElements() - (encryptedInputs[0]->GetNoiseScaleDeg() - 1) < 4) {
        encryptedInputs = fheonHEController.batch_bootstrap_function(encryptedInputs, encryptedInputs.size(), bootstrapIterations);
    }
    auto weightData = load_fc_weights(weights_folder + layer + "_weight.csv", outputs, inputs);
    auto biasData = load_bias(weights_folder + layer + "_bias.csv");
    biasData.resize(outputs);
    /** the masks follow the weighted sums (one level later); the bias is added to the masked products */
    int encode_level = encryptedInputs[0]->GetLevel() + encryptedInputs[0]->GetNoiseScaleDeg();
    auto masks = batchController.encode_batch_linear_packed_masks(blockSize, blockSize, numSlots, encode_level);
    auto bias = batchController.encode_batch_linear_packed_bias(biasData, blockSize, blockSize, numSlots, encode_level);
    return batchController.he_batch_linear_packed(encryptedInputs, weightData, bias, masks, blockSize, blockSize);
}
