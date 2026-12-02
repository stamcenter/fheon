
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
/** parts merged by every accumulator: a stride-2 block leaves its images in a quarter of the slots */
const int groupIterations = 4;

/** a stage of the pipeline: one channel of `batchSize` images of width x width per ciphertext (full ciphertexts) */
struct Stage {
    int width;
    int channels;
    int blocks;
    int batchSize;
};

vector<Stage> stages;
vector<vector<double>> imagesData;
int endImage = 0;
int numSlots = 1 << 14;
bool firstEncryption = true;

vector<Ctext> relu_all(BatchController &batchController, vector<Ctext> &encryptedInputs, int batchSize, int width, double scale);
vector<Ctext> convolution_block(BatchController &batchController, string layer, vector<Ctext> &encryptedInputs, int batchSize, int width,
                                int inputChannels, int outputChannels, int stride);
vector<Ctext> shortcut_convolution_block(BatchController &batchController, string layer, vector<Ctext> &encryptedInputs, int batchSize, int width,
                                int inputChannels, int outputChannels);
vector<Ctext> resnet_block(BatchController &batchController, string layer, vector<Ctext> encryptedInputs, int batchSize, int width,
                           int inputChannels, int outputChannels, bool bootstrapState, bool shortcutState);
void accumulate(vector<Ctext> &accumulator, vector<Ctext> &part, int index, int regionSlots);
vector<Ctext> pipeline_stage(BatchController &batchController, int s, int firstImage, int numGroups);
vector<Ctext> avgpool_fc_layer_block(BatchController &batchController, string layer, vector<Ctext> &encryptedInputs, const Stage &stage,
                                     int outputs, int outputsPerBlock);

int main(int argc, char *argv[]) {
    weights_folder = utils::root_path("weights/resnet34/");
    predictions_file = utils::root_path("runtime/results/TresNet34/fhepipelinepredictions.txt");
    auto runtime_config = parse_runtime_args(argc, argv, DEFAULT_TEST_SIZE, INDEX_VALUE);
    int index_value = runtime_config.index_value;

    /** the images are processed in groups of 16 (one full input ciphertext per channel); every stride-2 block is followed by an
     *  accumulator of 4 parts, so 4^3 = 64 groups (1024 images) fill the pipeline. Fewer images run the same circuit with partly
     *  filled accumulators, larger sets run one full pipeline after the other; the last group is completed with blank images. */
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
     * Standard-primitive pipeline with accumulators on ResNet34 (CIFAR-100): every ciphertext holds one channel of a whole group of
     * images and stays full: 16 images at width 32, 64 at width 16, 256 at width 8 and 1024 at width 4. Every stride-2 block runs on the
     * images of the previous stage, leaves them in a quarter of the slots, and the accumulator of the next stage cleans and merges 4 of
     * them. The global average pooling and the linear layer are one packed linear layer: the 100 logits of an image are in 7 chunks of 16 slots.
     **************************************************************************************************************************************/
    numSlots = 1 << heinitConfig.numSlots;
    int img_cols = 32;
    int numClasses = 100;
    vector<int> channelValues = {16, 32, 64, 128};
    vector<int> stageBlocks = {3, 4, 6, 3};
    int numStages = channelValues.size();
    for (int s = 0; s < numStages; s++) {
        int width = img_cols >> s;
        stages.push_back({width, channelValues[s], stageBlocks[s], numSlots / (width * width)});
    }
    int groupsPerPipeline = 1;
    for (int s = 1; s < numStages; s++) groupsPerPipeline *= groupIterations;
    int numPipelines = (numGroups + groupsPerPipeline - 1) / groupsPerPipeline;
    const Stage &lastStage = stages[numStages-1];
    int blockSize = lastStage.width * lastStage.width;
    int outputsPerBlock = std::min(numClasses, blockSize);
    cout << "---------------------------------RESNET34 STANDARD PIPELINE------------- " << numImages << " images (" << numPipelines
         << " pipeline(s) of up to " << groupsPerPipeline * inputBatchSize << ") --------------------------" << endl;
    auto printStageFill = [&](int pipelineImages) {
        for (int s = 0; s < numStages; s++) {
            int filled = std::min(stages[s].batchSize, pipelineImages);
            cout << "Stage " << s+1 << ": width " << stages[s].width << ", " << stages[s].channels << " ciphertexts of " << filled
                 << " images (capacity " << stages[s].batchSize << ")" << endl;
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
            rotkeys.push_back(batchController.generate_convolution_batch_rotation_positions(stages[s].batchSize, stages[s].width, 3, 1, 2));
        }
    }
    vector<int> merge_keys;
    for (int t = 1; t < groupIterations; t++) merge_keys.push_back(-t * (numSlots / groupIterations));
    rotkeys.push_back(merge_keys);
    rotkeys.push_back(batchController.generate_batch_linear_packed_rotation_positions(1, outputsPerBlock, blockSize));
    vector<int> rotation_positions = serialize_rotation_keys(rotkeys);
    cout << "This is the rotation positions (" << rotation_positions.size() << "): " << rotation_positions << endl;
    fheonHEController.generate_bootstrapping_and_rotation_keys(rotation_positions, heinitConfig.numSlots, "rotation_keys.bin", true, false);
    printDuration(begin_rotkeygen_time, "Rotation KeyGen Time", false);

    /********************************************************************************************************************************************/
    int img_depth = 3;
    /** trained on CIFAR-100 (fine labels) */
    imagesData = read_images(cifar100tPath, index_value + numImages, img_depth * img_cols * img_cols);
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
        auto logitChunks = avgpool_fc_layer_block(batchController, "layer_fc", convData, lastStage, numClasses, outputsPerBlock);

        string pipelineMessage = "Pipeline " + to_string(p+1) + " (" + to_string(pipelineImages) + " images) -- Run Time for Images "
                                 + to_string(pipelineFirst + 1) + " - " + to_string(pipelineFirst + pipelineImages);
        printDuration(pipeline_time, pipelineMessage, false);

        /** output k of image i of the pipeline is in slot i * 16 + k % outputsPerBlock of chunk k / outputsPerBlock */
        vector<vector<double>> decrypted;
        for (auto &chunk : logitChunks) decrypted.push_back(fheonHEController.decrypt_data(chunk, numSlots)->GetRealPackedValue());
        auto labels = report_batch_predictions(pipelineFirst, pipelineImages, numClasses, [&](int img, int k) {
            return decrypted[k / outputsPerBlock][img * blockSize + k % outputsPerBlock];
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
 * Stage s of the pipeline on numGroups groups of 16 images from firstImage on. The first stage encrypts one group and runs the
 * first convolution and its blocks; a later stage merges up to 4 outputs of the previous stage (4^(s-1) groups each) and runs its
 * remaining blocks. Every stage but the last ends with the stride-2 block of the next one, on its own images: the output holds them
 * in a quarter of the slots.
 */
vector<Ctext> pipeline_stage(BatchController &batchController, int s, int firstImage, int numGroups){
    const Stage &stage = stages[s];
    string stageLayer = "layer" + to_string(s+1);
    vector<Ctext> convData;
    int firstBlock = 1;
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
        convData = convolution_block(batchController, "layer0_conv1", convData, stage.batchSize, stage.width, img_depth, stage.channels, 1);
        convData = relu_all(batchController, convData, stage.batchSize, stage.width, relu_scales::resnet34_scale("layer0"));
    } else {
        /** the first block of the stage ran as the stride-2 block of the previous stage: merge 4 of its outputs */
        int partGroups = 1;
        for (int i = 1; i < s; i++) partGroups *= groupIterations;
        int quarterSlots = numSlots / groupIterations;
        for (int t = 0; t * partGroups < numGroups; t++) {
            int groups = std::min(partGroups, numGroups - t * partGroups);
            auto part = pipeline_stage(batchController, s - 1, firstImage + t * partGroups * inputBatchSize, groups);
            accumulate(convData, part, t, quarterSlots);
        }
        firstBlock = 2;
    }
    for (int block = firstBlock; block <= stage.blocks; block++) {
        /** the first block runs on the fresh ciphertexts */
        convData = resnet_block(batchController, stageLayer + "_block" + to_string(block), convData, stage.batchSize, stage.width,
                                stage.channels, stage.channels, !(s == 0 && block == 1), false);
    }
    if (s + 1 == static_cast<int>(stages.size())) {
        return convData;
    }
    /** stride-2 block of the next stage on the images of this one: its output fills a quarter of the slots */
    return resnet_block(batchController, "layer" + to_string(s+2) + "_block1", convData, stage.batchSize, stage.width,
                        stage.channels, stages[s+1].channels, true, true);
}

/** accumulator: the part (images in its first regionSlots slots) is cleaned and merged, accumulator += Rot(part, -index * regionSlots) */
void accumulate(vector<Ctext> &accumulator, vector<Ctext> &part, int index, int regionSlots){
    auto start_time = startTime();
    vector<double> cleaningValues = generate_mixed_mask(regionSlots, numSlots);
    Ptext cleaningMask = context->MakeCKKSPackedPlaintext(cleaningValues, 1, part[0]->GetLevel());
    if (index == 0) accumulator.resize(part.size());
    for (size_t ch = 0; ch < part.size(); ch++) {
        Ctext cleaned = context->EvalMult(part[ch], cleaningMask);
        if (index == 0) accumulator[ch] = cleaned;
        else accumulator[ch] = context->EvalAdd(accumulator[ch], context->EvalRotate(cleaned, -index * regionSlots));
    }
    printTiming("Accumulator merged part " + to_string(index) + "...", "Acc", start_time);
}

vector<Ctext> relu_all(BatchController &batchController, vector<Ctext> &encryptedInputs, int batchSize, int width, double scale){
    int totalSize = batchSize * width * width;
    /** the fixed bound of the layer (ReluScales.h) for every channel */
    auto scalingVals = relu_scales::channel_scales(encryptedInputs.size(), scale);
    return batchController.he_batch_relu(encryptedInputs, scalingVals, encryptedInputs.size(), totalSize, reluDegree);
}

vector<Ctext> convolution_block(BatchController &batchController, string layer, vector<Ctext> &encryptedInputs, int batchSize, int width,
                                int inputChannels, int outputChannels, int stride){
    if (layer.find("block") == std::string::npos && layer.find("_conv") == std::string::npos) { printModelLayer(layer); }
    int outputWidth = width / stride;
    string dataPath = weights_folder+layer;
    auto rawKernelData = load_batch_weights(dataPath+"_weight.csv", outputChannels, inputChannels, batchSize, 3, 3);
    auto rawBiasData = load_batch_bias(dataPath+"_bias.csv", outputChannels, batchSize, outputWidth * outputWidth);
    return batchController.he_batch_convolution_optimized(fheonHEController, encryptedInputs, rawKernelData, rawBiasData, batchSize, width,
                                                          inputChannels, outputChannels, stride);
}

vector<Ctext> shortcut_convolution_block(BatchController &batchController, string layer, vector<Ctext> &encryptedInputs, int batchSize, int width,
                                int inputChannels, int outputChannels){
    int outputWidth = width / 2;
    string dataPath = weights_folder+layer;
    auto rawKernelData = load_shortcut_batch_weights(dataPath+"_shortcut_weight.csv", batchSize, outputChannels, inputChannels, width * width);
    auto rawBiasData = load_batch_bias(dataPath+"_shortcut_bias.csv", outputChannels, batchSize, outputWidth * outputWidth);
    return batchController.he_batch_convolution_shortcut_optimized(fheonHEController, encryptedInputs, rawKernelData, rawBiasData, batchSize, width,
                                                                   inputChannels, outputChannels, 2);
}

/** a basic block on batchSize images of width x width; with shortcutState it is a stride-2 block, whose output is at width / 2 */
vector<Ctext> resnet_block(BatchController &batchController, string layer, vector<Ctext> encryptedInputs, int batchSize, int width,
                           int inputChannels, int outputChannels, bool bootstrapState, bool shortcutState){
    printModelLayer(layer);
    vector<Ctext> shortcuts = encryptedInputs;
    vector<Ctext> convData;
    if (shortcutState) {
        encryptedInputs = fheonHEController.batch_bootstrap_function(encryptedInputs, inputChannels, bootstrapIterations);
        convData = convolution_block(batchController, layer+"_conv1", encryptedInputs, batchSize, width, inputChannels, outputChannels, 2);
        shortcuts = shortcut_convolution_block(batchController, layer, encryptedInputs, batchSize, width, inputChannels, outputChannels);
        width = width / 2;
    } else {
        convData = convolution_block(batchController, layer+"_conv1", encryptedInputs, batchSize, width, inputChannels, outputChannels, 1);
    }
    if (bootstrapState) {
        convData = fheonHEController.batch_bootstrap_function(convData, outputChannels, bootstrapIterations);
    }
    convData = relu_all(batchController, convData, batchSize, width, relu_scales::resnet34_scale(layer, 1));
    auto secondConvData = convolution_block(batchController, layer+"_conv2", convData, batchSize, width, outputChannels, outputChannels, 1);
    vector<Ctext> sumData = batchController.he_batch_sum_ciphertexts(secondConvData, shortcuts, outputChannels);
    sumData = fheonHEController.batch_bootstrap_function(sumData, outputChannels, bootstrapIterations);
    return relu_all(batchController, sumData, batchSize, width, relu_scales::resnet34_scale(layer, 2));
}

vector<Ctext> avgpool_fc_layer_block(BatchController &batchController, string layer, vector<Ctext> &encryptedInputs, const Stage &stage,
                                     int outputs, int outputsPerBlock){
    printModelLayer(layer);
    /** the packed linear layer needs two levels: bootstrap only when they are not available */
    if (encryptedInputs[0]->GetElements()[0].GetNumOfElements() - (encryptedInputs[0]->GetNoiseScaleDeg() - 1) < 4) {
        encryptedInputs = fheonHEController.batch_bootstrap_function(encryptedInputs, encryptedInputs.size(), bootstrapIterations);
    }
    string dataPath = weights_folder+layer;
    auto fc_biasVector = load_bias(dataPath+"_bias.csv");
    auto fc_rawKernelData = load_fc_weights(dataPath+"_weight.csv", outputs, stage.channels);
    int blockSize = stage.width * stage.width;
    /** the masks follow the weighted sums (one level later); the bias is added to the masked products */
    int encode_level = encryptedInputs[0]->GetLevel() + encryptedInputs[0]->GetNoiseScaleDeg();
    auto masks = batchController.encode_batch_linear_packed_masks(blockSize, outputsPerBlock, numSlots, encode_level, 1.0 / blockSize);
    auto fc_biasEncoded = batchController.encode_batch_linear_packed_bias(fc_biasVector, blockSize, outputsPerBlock, numSlots, encode_level);
    /** global average pooling (sum over the slots of an image, 1/blockSize in the masks) and linear layer */
    return batchController.he_batch_linear_packed(encryptedInputs, fc_rawKernelData, fc_biasEncoded, masks, 1, outputsPerBlock, blockSize);
}
