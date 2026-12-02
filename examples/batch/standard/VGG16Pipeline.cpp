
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

#include <iostream>
#include <sys/stat.h>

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
/** images per input ciphertext (one channel of 16 CIFAR images of 32 x 32 fills the 16384 slots) */
int inputBatchSize = 16;  /** times the slot scale of the security level */
/** parts merged by every accumulator: an average pooling leaves its images in a quarter of the slots */
const int groupIterations = 4;
/** outputs per image block of the fully connected layers (the 4 slots of an image at width 2) */
const int fcPositions = 4;

/** a convolution of the network, with the 2x2 average pooling that follows it (if any) */
struct ConvLayer {
    string name;
    int inputChannels;
    int outputChannels;
    bool poolAfter;
};

/** a stage of the pipeline (the layers between two poolings): one channel of `batchSize` images of width x width per ciphertext */
struct Stage {
    int width;
    int batchSize;
    vector<ConvLayer> layers;
};

vector<Stage> stages;
vector<vector<double>> imagesData;
int endImage = 0;
int numSlots = 1 << 14;
bool firstEncryption = true;

/** levels left before a bootstrapping is needed (the bootstrapping itself needs 3 towers) */
int usable_levels(const Ctext &ct){
    return static_cast<int>(ct->GetElements()[0].GetNumOfElements()) - (static_cast<int>(ct->GetNoiseScaleDeg()) - 1) - 3;
}

vector<Ctext> bootstrap_all(vector<Ctext> &encryptedInputs);
vector<Ctext> relu_all(BatchController &batchController, vector<Ctext> &encryptedInputs, double scale);
vector<Ctext> convolution_block(BatchController &batchController, const ConvLayer &layer, vector<Ctext> &encryptedInputs, const Stage &stage);
vector<Ctext> pipeline_stage(BatchController &batchController, int s, int firstImage, int numGroups);
vector<Ctext> linear_block(BatchController &batchController, string layer, vector<Ctext> encryptedInputs, int inputs, int outputs,
                           int inputsPerBlock, int poolSize, bool reluAfter);

int main(int argc, char *argv[]) {
    weights_folder = utils::root_path("weights/vgg16/");
    predictions_file = utils::root_path("runtime/results/vgg16/fhebatchpipelinepredictions.txt");
    auto runtime_config = parse_runtime_args(argc, argv, DEFAULT_TEST_SIZE, INDEX_VALUE);
    int index_value = runtime_config.index_value;

    /** the images are processed in groups of 16 (one full input ciphertext per channel); every pooling is followed by an accumulator
     *  of 4 parts, so 4^4 = 256 groups (4096 images) fill the pipeline. Fewer images run the same circuit with partly filled
     *  accumulators; larger sets run one full pipeline after the other. The last group is completed with blank images. */
    if (runtime_config.test_size < 1) {
        cerr << "The test size must be at least 1 image." << endl;
        return 1;
    }
    int numImages = runtime_config.test_size;

    auto begin_time = startTime();
    printWelcomeMessage();
    bool loadContext = runtime_config.load_context;
    HEController::HEConfig heinitConfig;
    heinitConfig.ringDim = 15;
    heinitConfig.numSlots = 14;
    heinitConfig.mlevelBootstrap = 10;  /** one bootstrapping iteration leaves the levels the two iterations left with 11 */
    heinitConfig.dcrtBits = 46;
    heinitConfig.firstMod = 50;
    heinitConfig.numDigits = 3;  /** 3 digits: smaller key-switching keys and bootstrapping memory at the same speed */
    heinitConfig.levelBudget = {4, 4};
    heinitConfig.serialize = true;
    /** the bootstrapping keys and the EvalSum rotations are generated with the layer keys */
    heinitConfig.contextBootstrapKeys = false;
    heinitConfig.contextSumKeys = false;
    if (!runtime_config.keys_folder.empty()) {
        heinitConfig.keysFolder = runtime_config.keys_folder;
    }
    /** at a standard security level the ring OpenFHE picks holds more slots than numSlots: pack them all */
    heinitConfig.fillSlots = true;
    fheonHEController.load_context(heinitConfig, loadContext);
    /** slotScale: 1 at the performance-efficient level; at a standard level the ring holds slotScale times the slots this
     *  program is written for (2 for the 2^14-slot programs at 128 bits), and every ciphertext packs slotScale times more
     *  images. The batch sizes, the bootstrapped slot counts and the rotation splits below follow it */
    const int slotScale = fheonHEController.slot_scale(heinitConfig.numSlots);
    const int slotScaleLog2 = static_cast<int>(log2(slotScale));
    heinitConfig.numSlots += slotScaleLog2;
    inputBatchSize *= slotScale;
    int numGroups = num_batches(numImages, inputBatchSize);
    if (slotScale > 1) {
        cout << "Security level packing: " << slotScale << "x the images per ciphertext (" << (1 << heinitConfig.numSlots) << " slots)" << endl;
    }
    context = fheonHEController.getContext();
    BatchController batchController(context);
    printDuration(begin_time, loadContext ? "Context Loaded" : "Context Generated and Keys Serialization", false);

    /*************************************************** Network ***************************************************************************
     * Standard-primitive pipeline with accumulators on VGG (CIFAR-10): every ciphertext holds one channel of a whole group of images and
     * stays full: 16 images at width 32, 64 at width 16, 256 at width 8, 1024 at width 4 and 4096 at width 2. Every 2x2 average pooling
     * leaves its images in a quarter of the slots and the accumulator of the next stage merges 4 of them. The global average pooling and
     * the 3 fully connected layers are packed linear layers on blocks of 4 slots per image (1024 neurons: 256 ciphertexts).
     **************************************************************************************************************************************/
    numSlots = 1 << heinitConfig.numSlots;
    int img_cols = 32;
    int img_depth = 3;
    int numClasses = 10;
    int fcWidth = 1024;
    vector<ConvLayer> layers = {
        {"conv1", img_depth, 16, false},
        {"conv2", 16, 16, true},
        {"conv3", 16, 32, false},
        {"conv4", 32, 32, true},
        {"conv5", 32, 64, false},
        {"conv6", 64, 64, false},
        {"conv7", 64, 64, true},
        {"conv8", 64, 128, false},
        {"conv9", 128, 128, false},
        {"conv10", 128, 128, true},
        {"conv11", 128, 128, false},
        {"conv12", 128, 128, false},
        {"conv13", 128, 128, false},
    };
    /** stages: the layers between two poolings */
    stages.push_back({img_cols, numSlots / (img_cols * img_cols), {}});
    for (size_t i = 0; i < layers.size(); i++) {
        stages.back().layers.push_back(layers[i]);
        if (layers[i].poolAfter && i + 1 < layers.size()) {
            int width = stages.back().width / 2;
            stages.push_back({width, numSlots / (width * width), {}});
        }
    }
    int numStages = stages.size();
    int groupsPerPipeline = 1;
    for (int s = 1; s < numStages; s++) groupsPerPipeline *= groupIterations;
    int numPipelines = (numGroups + groupsPerPipeline - 1) / groupsPerPipeline;
    const Stage &lastStage = stages[numStages-1];
    int lastChannels = lastStage.layers.back().outputChannels;
    int blockSize = lastStage.width * lastStage.width;
    cout << "---------------------------------VGG16 STANDARD PIPELINE------------- " << numImages << " images (" << numPipelines
         << " pipeline(s) of up to " << groupsPerPipeline * inputBatchSize << ") --------------------------" << endl;
    auto printStageFill = [&](int pipelineImages) {
        for (int s = 0; s < numStages; s++) {
            int filled = std::min(stages[s].batchSize, pipelineImages);
            cout << "Stage " << s+1 << ": width " << stages[s].width << ", " << stages[s].layers.size() << " convolution(s), ciphertexts of "
                 << filled << " images (capacity " << stages[s].batchSize << ")" << endl;
        }
    };
    printStageFill(std::min(numImages, groupsPerPipeline * inputBatchSize));

    /*********************************************** Key Generation (one file) ****************************************************************
     * Every stage bootstraps full ciphertexts (16384 slots): one set of bootstrapping keys and the rotations of every stage.
     **********************************************************************************************************************************************/
    auto begin_rotkeygen_time = startTime();
    vector<vector<int>> rotkeys;
    for (int s = 0; s < numStages; s++) {
        rotkeys.push_back(batchController.generate_convolution_batch_rotation_positions(stages[s].batchSize, stages[s].width, 3, 1, 1));
        if (s + 1 < numStages) {
            rotkeys.push_back(batchController.generate_avgpool_batch_optimized_rotation_positions(stages[s].batchSize, stages[s].width, 2, 2));
        }
    }
    vector<int> merge_keys;
    for (int t = 1; t < groupIterations; t++) merge_keys.push_back(-t * (numSlots / groupIterations));
    rotkeys.push_back(merge_keys);
    rotkeys.push_back(batchController.generate_batch_linear_packed_rotation_positions(1, fcPositions, blockSize));
    rotkeys.push_back(batchController.generate_batch_linear_packed_rotation_positions(fcPositions, fcPositions));
    vector<int> rotation_positions = serialize_rotation_keys(rotkeys);
    cout << "This is the rotation positions (" << rotation_positions.size() << "): " << rotation_positions << endl;
    fheonHEController.generate_bootstrapping_and_rotation_keys(rotation_positions, heinitConfig.numSlots, "rotation_keys.bin", true, false);
    printDuration(begin_rotkeygen_time, "Rotation KeyGen Time", false);

    /********************************************************************************************************************************************/
    imagesData = read_images(cifar10tPath, index_value + numImages, img_depth * img_cols * img_cols);
    endImage = index_value + numImages;

    vector<int> predictions;
    auto inference_time = startTime();
    for (int p = 0; p < numPipelines; p++) {
        auto pipeline_time = startTime();
        int pipelineGroups = std::min(groupsPerPipeline, numGroups - p * groupsPerPipeline);
        int pipelineFirst = index_value + p * groupsPerPipeline * inputBatchSize;
        int pipelineImages = std::min(pipelineGroups * inputBatchSize, endImage - pipelineFirst);
        cout << endl << "=============== Pipeline " << p+1 << "/" << numPipelines << ": images " << pipelineFirst+1 << " - "
             << pipelineFirst+pipelineImages << " (" << pipelineGroups << " groups of " << inputBatchSize << ") ===============" << endl;
        if (numPipelines > 1) printStageFill(pipelineImages);

        auto convData = pipeline_stage(batchController, numStages - 1, pipelineFirst, pipelineGroups);

        /*** global average pooling + fully connected layers: 4 neurons of every image per ciphertext */
        auto fcData = linear_block(batchController, "fc1", convData, lastChannels, fcWidth, 1, blockSize, true);
        fcData = linear_block(batchController, "fc2", fcData, fcWidth, fcWidth, fcPositions, 1, true);
        auto logitChunks = linear_block(batchController, "fc3", fcData, fcWidth, numClasses, fcPositions, 1, false);

        string pipelineMessage = "Pipeline " + to_string(p+1) + " (" + to_string(pipelineImages) + " images) -- Run Time for Images "
                                 + to_string(pipelineFirst + 1) + " - " + to_string(pipelineFirst + pipelineImages);
        printDuration(pipeline_time, pipelineMessage, false);

        /** output k of image i of the pipeline is in slot i * 4 + k % 4 of chunk k / 4 (images in the order they were read) */
        vector<vector<double>> decrypted;
        for (auto &chunk : logitChunks) decrypted.push_back(fheonHEController.decrypt_data(chunk, numSlots)->GetRealPackedValue());
        auto labels = report_batch_predictions(pipelineFirst, pipelineImages, numClasses, [&](int img, int k) {
            return decrypted[k / fcPositions][img * blockSize + k % fcPositions];
        }, predictions_file);
        predictions.insert(predictions.end(), labels.begin(), labels.end());
    }
    string infereMessage = "Batch Size (" + to_string(numImages) + ") -- Total Run Time for Images " + to_string(index_value + 1) + " - " + to_string(index_value + numImages);
    printDuration(inference_time, infereMessage, false);
    cout << "Batch Predictions: " << predictions << endl;
    printBatchDurations(numImages);
    cout << "All predicted results printed to File." << endl;
    clear_images(imagesData, index_value + numImages);
    return 0;
}

/**
 * Stage s of the pipeline on numGroups groups of 16 images from firstImage on. The first stage encrypts one group; a later stage
 * merges up to 4 outputs of the previous stage (4^(s-1) groups each) with its accumulator. The convolutions of the stage follow
 * (convolution, bootstrapping, ReLU; the first convolution of the network runs on the fresh ciphertexts), and every stage but the
 * last ends with its average pooling, which leaves the images in a quarter of the slots (zero elsewhere).
 */
vector<Ctext> pipeline_stage(BatchController &batchController, int s, int firstImage, int numGroups){
    const Stage &stage = stages[s];
    vector<Ctext> convData;
    if (s == 0) {
        int img_depth = 3;
        int groupImages = std::min(inputBatchSize, endImage - firstImage);
        auto batchedImages = batch_images(imagesData, firstImage, inputBatchSize, endImage);
        auto inputDatas = convert_inputData(batchedImages, inputBatchSize, img_depth, stage.width * stage.width);
        for (int ch = 0; ch < img_depth; ch++) {
            /** the timers start with the first encryption of the run */
            convData.push_back(fheonHEController.encrypt_input(inputDatas[ch], ch == 0 && firstEncryption));
        }
        firstEncryption = false;
        cout << endl << firstImage+1 << " to " << firstImage+groupImages << " - (" << convData.size() << " input channels) images Read, Normalized and Encrypt"
             << (groupImages < inputBatchSize ? " (completed with " + to_string(inputBatchSize - groupImages) + " blank images)" : "") << endl;
    } else {
        int partGroups = 1;
        for (int i = 1; i < s; i++) partGroups *= groupIterations;
        int quarterSlots = numSlots / groupIterations;
        for (int t = 0; t * partGroups < numGroups; t++) {
            int groups = std::min(partGroups, numGroups - t * partGroups);
            auto part = pipeline_stage(batchController, s - 1, firstImage + t * partGroups * inputBatchSize, groups);
            auto start_time = startTime();
            /** the pooled parts are zero outside their quarter (the pooling cleans them): rotate and add */
            for (size_t ch = 0; ch < part.size(); ch++) {
                if (t == 0) convData.push_back(part[ch]);
                else convData[ch] = context->EvalAdd(convData[ch], context->EvalRotate(part[ch], -t * quarterSlots));
            }
            printTiming("Accumulator merged part " + to_string(t) + "...", "Acc", start_time);
        }
        /** the convolution needs its levels after the pooling: bootstrap only when they are not available */
        if (usable_levels(convData[0]) < 2) {
            convData = bootstrap_all(convData);
        }
    }
    for (size_t i = 0; i < stage.layers.size(); i++) {
        convData = convolution_block(batchController, stage.layers[i], convData, stage);
        if (s > 0 || i > 0) {
            convData = bootstrap_all(convData);
        }
        convData = relu_all(batchController, convData, relu_scales::vgg16_scale(stage.layers[i].name));
    }
    if (s + 1 == static_cast<int>(stages.size())) {
        return convData;
    }
    convData = bootstrap_all(convData);
    int channels = stage.layers.back().outputChannels;
    return batchController.he_optimzed_batch_avgPool(convData, stage.batchSize, stage.width, channels, 2, 2);
}

vector<Ctext> bootstrap_all(vector<Ctext> &encryptedInputs){
    return fheonHEController.batch_bootstrap_function(encryptedInputs, encryptedInputs.size(), bootstrapIterations);
}

vector<Ctext> relu_all(BatchController &batchController, vector<Ctext> &encryptedInputs, double scale){
    /** the fixed bound of the layer (ReluScales.h) for every ciphertext (one channel, or 4 neurons, of all the images) */
    auto scalingVals = relu_scales::channel_scales(encryptedInputs.size(), scale);
    return batchController.he_batch_relu(encryptedInputs, scalingVals, encryptedInputs.size(), numSlots, reluDegree);
}

vector<Ctext> convolution_block(BatchController &batchController, const ConvLayer &layer, vector<Ctext> &encryptedInputs, const Stage &stage){
    printModelLayer(layer.name);
    string dataPath = weights_folder+layer.name;
    auto rawKernelData = load_batch_weights(dataPath+"_weight.csv", layer.outputChannels, layer.inputChannels, stage.batchSize, 3, 3);
    auto rawBiasData = load_batch_bias(dataPath+"_bias.csv", layer.outputChannels, stage.batchSize, stage.width * stage.width);
    return batchController.he_batch_convolution_optimized(fheonHEController, encryptedInputs, rawKernelData, rawBiasData, stage.batchSize, stage.width,
                                                          layer.inputChannels, layer.outputChannels, 1);
}

/** a fully connected layer on blocks of 4 slots per image (poolSize > 1: global average pooling of one channel per ciphertext first) */
vector<Ctext> linear_block(BatchController &batchController, string layer, vector<Ctext> encryptedInputs, int inputs, int outputs,
                           int inputsPerBlock, int poolSize, bool reluAfter){
    printModelLayer(layer);
    /** the packed linear layer needs two levels: bootstrap only when they are not available */
    if (usable_levels(encryptedInputs[0]) < 2) {
        encryptedInputs = bootstrap_all(encryptedInputs);
    }
    string dataPath = weights_folder+layer;
    auto biasVector = load_bias(dataPath+"_bias.csv");
    auto rawWeights = load_fc_weights(dataPath+"_weight.csv", outputs, inputs);
    int blockSize = stages.back().width * stages.back().width;
    /** the masks follow the weighted sums (one level later); the bias is added to the masked products */
    int encode_level = encryptedInputs[0]->GetLevel() + encryptedInputs[0]->GetNoiseScaleDeg();
    auto masks = batchController.encode_batch_linear_packed_masks(blockSize, fcPositions, numSlots, encode_level, 1.0 / poolSize);
    auto biasEncoded = batchController.encode_batch_linear_packed_bias(biasVector, blockSize, fcPositions, numSlots, encode_level);
    auto fcData = batchController.he_batch_linear_packed(encryptedInputs, rawWeights, biasEncoded, masks, inputsPerBlock, fcPositions, poolSize);
    if (reluAfter) {
        fcData = bootstrap_all(fcData);
        fcData = relu_all(batchController, fcData, relu_scales::vgg16_scale(layer));
    }
    return fcData;
}
