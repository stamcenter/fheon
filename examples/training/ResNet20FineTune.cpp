
/************************************************************************************************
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
**********************************************************************************************/

/** Encrypted-domain fine-tuning driver for the CIFAR ResNet20 model. */

#include <iostream>
#include <sys/stat.h>
#include <filesystem>

#include "fheon/core/HEController.h"
#include "fheon/inference/ANNController.h"
#include "fheon/training/TrainSupportController.h"
#include "fheon/training/TrainStandardForwardPassController.h"
#include "fheon/training/TrainStandardBackwardPassController.h"
#include "ReluScales.h"
using namespace fheon;

using namespace std;

#ifndef DEFAULT_TEST_SIZE
#define DEFAULT_TEST_SIZE 16
#endif

#ifndef INDEX_VALUE
#define INDEX_VALUE 0
#endif

CryptoContext<DCRTPoly> context;
HEController fheonHEController(context);
ANNController fheonANNController(context);
TrainSupportController fheonTrainSupportController(context);
/** the standard training controllers (same layers, files and keys as TrainForwardPassController /
 *  TrainBackwardPassController, multithreaded) with the precision fixes: 2-iteration bootstrapping with its
 *  precision argument, batch norm started per channel from the running variances, softmax by repeated squaring */
TrainStandardForwardPassController fheonTrainForwardPassController(context);
TrainStandardBackwardPassController fheonTrainBackwardPassController(context);

int batchSize = 16;

// channels[0..4] = {stem_in, stage1_out, stage2_out, stage3_out, num_classes}
vector<int> channels = {3, 16, 32, 64, 10};
// dataWidths[0..3] = spatial width at stem/stage1, stage2, stage3, post-globalpool
vector<int> dataWidths = {32, 16, 8, 1};
vector<int> dataSizes = {1024, 256, 64}; // dataWidths[0..2] squared

int kernelWidth = 3;
int paddingLen = 1;
int polyDegree = 59;
int newtonApproxDegree = 3;
int taylorApproxDegree = 3;
/** EvalBootstrap iterations (2 = the precise 2-iteration bootstrapping, with bootstrapPrecision below) */
int bootstrapIterations = 2;
int numClasses = 10;
double learningRate = 0.01;
/** loss scaling: the initial gradient is multiplied by gradScale and every update uses learningRate / gradScale, so
 *  the deep gradients stay above the bootstrapping noise (~3e-7 at precision 15) without changing the step. Keep the
 *  scaled gradients well inside the bootstrapping range (|x| < ~32): check the "max |gradient|" lines before raising it */
double gradScale = 1.0;
/** ReLU Chebyshev interval [-B, B], B = reluBoundMargin * max(scale, 1), scale = ceil(max |input|) of the batch */
double reluBoundMargin = 1.0;

// Placeholder until real per-layer activation variance is measured (see file
// header) -- TrainModel.cpp's own BN initVal constants were only tuned after
// inspecting real data through the same debugging process this session used.
/** fallback start of Newton's 1/sqrt(var) when a layer has no <layer>_running_var.csv (a constant start only converges
 *  near var = 1 / start^2: the batch variances of the pretrained network span 1e-13 ... 2) */
double bnInitVal = 0.5;
/** batch norm epsilon (PyTorch's default) */
double bnEpsilon = 1e-5;
/** bound on |logit| for the softmax by repeated squaring (the pretrained logits reach ~16) */
double logitBound = 32.0;
/** precision (bits) of the first of the 2 bootstrapping iterations: 0 (OpenFHE's default) leaves ~8e-3 error on deep
 *  ciphertexts at these parameters, 15 gives ~3e-7 */
int bootstrapPrecision = 15;
vector<int> printingCtxt = {1, 16};

/** learning rate of the updates (see gradScale) */
static inline double stepRate() { return learningRate / gradScale; }

/** raw ciphertext files instead of OpenFHE's serialization (see TrainSupportController::raw_storage) */
const bool rawStorage = true;

static inline vector<Ctext> refresh(vector<Ctext>& cts) {
    return fheonHEController.batch_bootstrap_function(cts, cts.size(), bootstrapIterations);
}

/** largest |value| of the first n slots over the channels, against the bootstrapping noise (testing only: decrypts) */
static void print_gradient_magnitude(const string& label, vector<Ctext>& grads, int n) {
    double m = 0.0;
    for (auto& g : grads) {
        auto v = fheonHEController.decrypt_data(g, n)->GetRealPackedValue();
        for (double x : v) m = std::max(m, std::abs(x));
    }
    cout << "  max |gradient| " << label << ": " << m << " (" << (m / 3e-7) << " x the bootstrapping noise)" << endl;
}

static vector<Ctext> load_cached(const string& prefix, int count) {
    vector<Ctext> cached(count);
    for (int c = 0; c < count; c++) {
        string fileName = prefix + to_string(c);
        cached[c] = fheonTrainBackwardPassController.deserialize_and_load(fileName);
    }
    return cached;
}

static inline void printStep(const string& label) {
    cout << "\n[" << label << "]" << endl;
}

static inline void printBlock(const string& label) {
    cout << "\n========== " << label << " ==========" << endl;
}

static inline void bind_training_contexts(CryptoContext<DCRTPoly>& activeContext) {
    fheonANNController.setContext(activeContext);
    fheonTrainSupportController.setContext(activeContext);
    fheonTrainForwardPassController.setContext(activeContext);
    fheonTrainBackwardPassController.setContext(activeContext);
}

/**
 * Batch norm with Newton's 1/sqrt(var + eps) of every channel started from the pretrained running variance
 * (weights_folder + <layer>_running_var.csv, see python/training/export_tuneresnet20_weights.py), the statistics of
 * all channels packed in one ciphertext (he_forward_batch_norm_v2). Falls back to the constant start bnInitVal (which
 * does not converge over the range of the batch variances) when the file is missing.
 */
vector<Ctext> batch_norm_forward(vector<Ctext>& x, int bnSize, const string& layerName, bool isBootstrap, bool pretrainedFromCsv) {
    string path = weights_folder + layerName + "_running_var.csv";
    vector<double> runningVar;
    if (std::filesystem::exists(path)) runningVar = utilsbatchdata::flatten_csv_data(utilsbatchdata::loadCSV(path));
    vector<double> inverseStdInit(x.size(), bnInitVal);
    if (runningVar.size() < x.size()) {
        cout << "  [warning] " << path << " missing: batch norm Newton starts from the constant " << bnInitVal << endl;
    } else {
        for (size_t c = 0; c < x.size(); c++) inverseStdInit[c] = 1.0 / std::sqrt(std::max(0.0, runningVar[c]) + bnEpsilon);
    }
    return fheonTrainForwardPassController.he_forward_batch_norm_v2(x, bnSize, inverseStdInit, newtonApproxDegree, layerName, isBootstrap,
                                                                    pretrainedFromCsv, bnEpsilon);
}

/** Forward pass for one ResNet basic block, including its cached activations. */
vector<Ctext> resnet_block_forward(vector<Ctext>& input, string blockName, int batchSz, int inputWidth,
                                     int inputChannels, int outputChannels, bool downsample) {

    int stride = downsample ? 2 : 1;
    int outputWidth = inputWidth / stride;
    int bnSize = batchSz * outputWidth * outputWidth;

    auto freshInput = refresh(input);

    cout << "[resnet_block_forward] " << blockName << " (inCh=" << inputChannels
         << ", outCh=" << outputChannels << ", stride=" << stride
         << ", inW=" << inputWidth << ", outW=" << outputWidth
         << ", downsample=" << downsample << ")" << endl;

    auto x = fheonTrainForwardPassController.he_forward_convolution_optimized_v2(freshInput, batchSz, inputWidth, inputChannels,
                                                                    outputChannels, stride, blockName + "_conv1", true);
    /** a stride-1 convolution leaves 10 of the 11 levels of its refreshed input: batch norm runs on it directly (its
     *  statistics are bootstrapped packed, and its output depth comes from Newton's branch). The stride-2 downsampling
     *  takes ~6 levels: refreshed. */
    if (downsample) x = refresh(x);
    x = batch_norm_forward(x, bnSize, blockName + "_bn1", true, true);
    x = refresh(x);
    auto scales = relu_scales::channel_scales(outputChannels, relu_scales::tuneresnet20_scale(blockName, 1));
    x = fheonTrainForwardPassController.he_forward_relu_v2(x, scales, outputChannels, bnSize, polyDegree, blockName + "_relu1", reluBoundMargin);

    x = refresh(x);
    x = fheonTrainForwardPassController.he_forward_convolution_optimized_v2(x, batchSz, outputWidth, outputChannels,
                                                        outputChannels, 1, blockName + "_conv2", true);
    x = batch_norm_forward(x, bnSize, blockName + "_bn2", true, true);   // stride 1: no refresh (see bn1)

    cout << "[resnet_block_forward] " << blockName << " first set finished" << endl;

    vector<Ctext> shortcut;
    if (downsample) {
        shortcut = fheonTrainForwardPassController.he_forward_convolution_shortcut_optimized_v2(freshInput, batchSz, inputWidth,
                                                                inputChannels, outputChannels, stride, blockName + "_shortcut", true);
        shortcut = refresh(shortcut);
        shortcut = batch_norm_forward(shortcut, bnSize, blockName + "_bn_shortcut", true, true);
    } else {
        shortcut = freshInput; // identity shortcut: inputChannels == outputChannels, inputWidth == outputWidth
    }

    vector<Ctext> sum(outputChannels);
    for (int oc = 0; oc < outputChannels; oc++) {
        sum[oc] = context->EvalAdd(x[oc], shortcut[oc]);
    }
    sum = refresh(sum);
    scales = relu_scales::channel_scales(outputChannels, relu_scales::tuneresnet20_scale(blockName, 2));
    // he_forward_relu_v2 caches its own input (the residual sum) under blockName+"_relu2" --
    // no dedicated "residual sum" primitive/cache is needed for the backward split below.
    auto out = fheonTrainForwardPassController.he_forward_relu_v2(sum, scales, outputChannels, bnSize, polyDegree, blockName + "_relu2",
                                                                  reluBoundMargin);

    return out;
}


/** Backward pass for one ResNet basic block, including both residual branches. */
vector<Ctext> resnet_block_backward(vector<Ctext>& gradOutput, string blockName, int batchSz, int inputWidth,
                                      int inputChannels, int outputChannels, bool downsample) {
    int stride = downsample ? 2 : 1;
    int outputWidth = inputWidth / stride;
    int bnSize = batchSz * outputWidth * outputWidth;

    /** no refresh of the incoming gradient: it comes from a convolution backward (10 levels left) or the pooling
     *  backward (9), and the ReLU backward multiplies it once by the derivative (computed from the cached input), after
     *  which dSum is refreshed */
    auto& freshGradOutput = gradOutput;

    cout << "[resnet_block_backward] " << blockName << " (inCh=" << inputChannels
         << ", outCh=" << outputChannels << ", stride=" << stride
         << ", inW=" << inputWidth << ", outW=" << outputWidth
         << ", downsample=" << downsample << ")" << endl;

    /** the derivative of a ReLU from its cached input, with the fixed bound of the forward ReLU (ReluScales.h) */
    auto relu2ForwardAct = load_cached(blockName + "_relu2_channel_", outputChannels);
    auto scales = relu_scales::channel_scales(outputChannels, relu_scales::tuneresnet20_scale(blockName, 2));
    auto dSum = fheonTrainBackwardPassController.backward_pass_relu_v2(freshGradOutput, relu2ForwardAct, scales, polyDegree,
                                                                       blockName + "_relu2", reluBoundMargin);
    dSum = refresh(dSum);

    // The residual sum sends the same gradient to the main and shortcut branches.
    auto dBn2 = fheonTrainBackwardPassController.backward_pass_batch_norm_v2(dSum, bnSize, stepRate(), blockName + "_bn2");
    dBn2 = refresh(dBn2);
    auto dConv2 = fheonTrainBackwardPassController.backward_pass_convolution_v2(
        dBn2, batchSz, outputWidth, outputChannels, outputChannels, kernelWidth, stepRate(), blockName + "_conv2", 1);
    // no refresh: the convolution backward leaves 10 levels, the ReLU backward takes 1 and is refreshed

    auto relu1ForwardAct = load_cached(blockName + "_relu1_channel_", outputChannels);
    scales = relu_scales::channel_scales(outputChannels, relu_scales::tuneresnet20_scale(blockName, 1));
    auto dRelu1 = fheonTrainBackwardPassController.backward_pass_relu_v2(dConv2, relu1ForwardAct, scales, polyDegree,
                                                                         blockName + "_relu1", reluBoundMargin);
    dRelu1 = refresh(dRelu1);
    auto dBn1 = fheonTrainBackwardPassController.backward_pass_batch_norm_v2(dRelu1, bnSize, stepRate(), blockName + "_bn1");
    dBn1 = refresh(dBn1);
    auto dConv1 = fheonTrainBackwardPassController.backward_pass_convolution_v2(dBn1, batchSz, inputWidth, inputChannels, outputChannels,
                                                        kernelWidth, stepRate(), blockName + "_conv1", stride);

    // Shortcut branch
    vector<Ctext> dShortcutInput;
    if (downsample) {
        auto dBnShortcut = fheonTrainBackwardPassController.backward_pass_batch_norm_v2(dSum, bnSize, stepRate(), blockName + "_bn_shortcut");
        dBnShortcut = refresh(dBnShortcut);
        dShortcutInput = fheonTrainBackwardPassController.backward_pass_convolution_shortcut_v2(
            dBnShortcut, batchSz, inputWidth, inputChannels, outputChannels, stride, stepRate(), blockName + "_shortcut");
    } else {
        dShortcutInput = dSum; // identity shortcut: gradient flows straight through unchanged
    }

    vector<Ctext> gradInput(inputChannels);
    for (int ic = 0; ic < inputChannels; ic++) {
        gradInput[ic] = context->EvalAdd(dConv1[ic], dShortcutInput[ic]);
    }
    return gradInput;
}




int main(int argc, char *argv[]) {

    auto runtime_config = parse_runtime_args(argc, argv, DEFAULT_TEST_SIZE, INDEX_VALUE);
    int index_value = runtime_config.index_value;


    auto begin_time = startTime();
    printWelcomeMessage();
    cout << "Initializing FHEON ResNet20 Fine-Tuning Controller..." << endl;

    HEController::HEConfig heinitConfig;
    heinitConfig.ringDim = 15;
    heinitConfig.numSlots = 14;
    heinitConfig.mlevelBootstrap = 12;
    heinitConfig.dcrtBits = 46;
    heinitConfig.firstMod = 50;
    heinitConfig.numDigits = 4;
    heinitConfig.levelBudget = {3, 3};
    heinitConfig.serialize = true;
    heinitConfig.keysFolder = utils::root_path("runtime/keys/");
    if (!runtime_config.keys_folder.empty()) {
        heinitConfig.keysFolder = runtime_config.keys_folder;
    }

    TrainSupportController::raw_storage = rawStorage;

    fheonHEController.load_context(heinitConfig, runtime_config.load_context);
    printDuration(begin_time, runtime_config.load_context ? "Context Loaded" : "Context Generated and Keys Serialization", false);

    context = fheonHEController.getContext();
    bind_training_contexts(context);

    /** precise 2-iteration bootstrapping everywhere: the model's batch bootstrapping and the controllers' own */
    fheonHEController.set_bootstrap_precision(bootstrapPrecision);
    fheonTrainForwardPassController.setBootstrapPrecision(bootstrapPrecision);
    fheonTrainBackwardPassController.setBootstrapPrecision(bootstrapPrecision);
    auto groupBootstrap = [](vector<Ctext>& cts) { return refresh(cts); };
    fheonTrainForwardPassController.setBootstrapFunction(groupBootstrap);
    fheonTrainBackwardPassController.setBootstrapFunction(groupBootstrap);

    vector<double> zeroVec(1 << heinitConfig.numSlots, 0.0);
    vector<double> onesVec(1 << heinitConfig.numSlots, 1.0);
    auto encrytedZero = fheonHEController.encrypt_input(zeroVec);
    auto encrytedOne = fheonHEController.encrypt_input(onesVec);
    fheonTrainSupportController.setEncryptedZeros(encrytedZero);
    fheonTrainSupportController.setEncryptedOnes(encrytedOne);
    fheonTrainForwardPassController.setEncryptedZeros(encrytedZero);
    fheonTrainForwardPassController.setEncryptedOnes(encrytedOne);
    fheonTrainBackwardPassController.setEncryptedZeros(encrytedZero);
    fheonTrainBackwardPassController.setEncryptedOnes(encrytedOne);
    fheonTrainBackwardPassController.setHEController(&fheonHEController);

    /* Keep all rotation families in one keyset and CryptoContext. */
    printBlock("Rotation Key Generation");
    auto keyGenStart = startTime();

    // Rotation keys for each convolution width and stride.
    auto width32_stride1_keys = fheonTrainSupportController.generate_convolution_batch_rotation_positions(batchSize, dataWidths[0], kernelWidth, paddingLen, 1);
    auto width32_stride2_keys = fheonTrainSupportController.generate_convolution_batch_rotation_positions(batchSize, dataWidths[0], kernelWidth, paddingLen, 2);
    auto width16_stride1_keys = fheonTrainSupportController.generate_convolution_batch_rotation_positions(batchSize, dataWidths[1], kernelWidth, paddingLen, 1);
    auto width16_stride2_keys = fheonTrainSupportController.generate_convolution_batch_rotation_positions(batchSize, dataWidths[1], kernelWidth, paddingLen, 2);
    auto width8_stride1_keys = fheonTrainSupportController.generate_convolution_batch_rotation_positions(batchSize, dataWidths[2], kernelWidth, paddingLen, 1);

    // Rotation keys for downsampling and global-pool backward dilation.
    auto dilate_stage2_keys = fheonTrainBackwardPassController.backward_dilate_indices(batchSize, dataWidths[1], 2);
    auto dilate_stage3_keys = fheonTrainBackwardPassController.backward_dilate_indices(batchSize, dataWidths[2], 2);
    auto dilate_globalpool_keys = fheonTrainBackwardPassController.backward_dilate_logdepth_indices(batchSize, 1, dataWidths[2]);

    // Log-depth dilation keys used by strided convolution backward passes.
    auto dilate_logdepth_stage2_keys = fheonTrainBackwardPassController.backward_dilate_logdepth_indices(batchSize, dataWidths[1], 2);
    auto dilate_logdepth_stage3_keys = fheonTrainBackwardPassController.backward_dilate_logdepth_indices(batchSize, dataWidths[2], 2);

    // Broadcast and global-pool smear keys.
    auto norm_stage1_keys = fheonTrainSupportController.generate_normalization_rotation_positions(batchSize * dataSizes[0]);
    auto norm_stage2_keys = fheonTrainSupportController.generate_normalization_rotation_positions(batchSize * dataSizes[1]);
    auto norm_stage3_keys = fheonTrainSupportController.generate_normalization_rotation_positions(batchSize * dataSizes[2]);
    auto norm_globalpool_keys = fheonTrainSupportController.generate_normalization_rotation_positions(dataSizes[2]);

    // Packing / unpacking of the per-channel batch norm statistics (he_forward_batch_norm_v2): +-1, +-2, ..., +-32.
    auto bn_packing_keys = TrainStandardForwardPassController::bn_packing_rotation_positions(channels[3]);

    vector<vector<int>> allKeyFamilies = {
        width32_stride1_keys, width32_stride2_keys, width16_stride1_keys,
        width16_stride2_keys, width8_stride1_keys,
        dilate_stage2_keys, dilate_stage3_keys, dilate_globalpool_keys,
        dilate_logdepth_stage2_keys, dilate_logdepth_stage3_keys,
        norm_stage1_keys, norm_stage2_keys, norm_stage3_keys, norm_globalpool_keys,
        bn_packing_keys
    };
    auto allRotationKeys = serialize_rotation_keys(allKeyFamilies);
    cout << "  combined rotation keys: " << allRotationKeys.size() << endl;
    fheonHEController.generate_bootstrapping_and_rotation_keys(
        allRotationKeys, heinitConfig.numSlots, "resnet20_all_v2.bin", true, true);
    printDuration(keyGenStart, "Rotation and Bootstrapping Keys Generation", false);

    fheonTrainSupportController.welcomeToTrainingMessage();

    string dataPath = utils::root_path("datasets/exported_samples");
    ofstream predictedOutputsFile;
    std::filesystem::create_directories(utils::root_path("runtime/results/Training"));
    predictedOutputsFile.open(utils::root_path("runtime/results/Training/resnet20_predicted_outputs.txt"), ios_base::app);

    printBlock("Batch Data Load + Encryption");
    auto batchedImages = readBatchCIFAR10Images(dataPath, index_value, batchSize, true);
    auto batchedLabels = readBatchedCIFAR10Labels(dataPath, index_value, batchSize);
    auto inputDatas = convert_inputData(batchedImages, batchSize, channels[0], dataSizes[0]);
    cout << "   Images: " << batchedImages.size() << "   Channels: " << inputDatas.size()
         << "   Labels: " << batchedLabels << endl;
    auto encryptedInputs = fheonHEController.encrypt_multiple_inputs(inputDatas);

    /** forward pass **/
    printBlock("Stem: Conv0 -> BN0 -> ReLU0");
    auto forwardData = fheonTrainForwardPassController.he_forward_convolution_optimized_v2(encryptedInputs, batchSize, dataWidths[0], channels[0], 
                                                            channels[1], 1, "layer0_conv1", true);
    int stemBnSize = batchSize * dataSizes[0];
    forwardData = batch_norm_forward(forwardData, stemBnSize, "layer0_bn1", false, true);
    auto scales = relu_scales::channel_scales(channels[1], relu_scales::tuneresnet20_scale("layer0"));
    forwardData = fheonTrainForwardPassController.he_forward_relu_v2(forwardData, scales, channels[1], stemBnSize, polyDegree, "layer0_relu1",
                                                                     reluBoundMargin);
    fheonHEController.decrypt_batch_data(forwardData, printingCtxt[0], printingCtxt[1]);

    printBlock("Stage 1: 3 BasicBlocks (16->16, stride 1)");
    forwardData = resnet_block_forward(forwardData, "layer1_block1", batchSize, dataWidths[0], channels[1], channels[1], false);
    forwardData = resnet_block_forward(forwardData, "layer1_block2", batchSize, dataWidths[0], channels[1], channels[1], false);
    forwardData = resnet_block_forward(forwardData, "layer1_block3", batchSize, dataWidths[0], channels[1], channels[1], false);
    fheonHEController.decrypt_batch_data(forwardData, printingCtxt[0], printingCtxt[1]);

    printBlock("Stage 2: 3 BasicBlocks (16->32, first stride 2)");
    forwardData = resnet_block_forward(forwardData, "layer2_block1", batchSize, dataWidths[0], channels[1], channels[2], true);
    forwardData = resnet_block_forward(forwardData, "layer2_block2", batchSize, dataWidths[1], channels[2], channels[2], false);
    forwardData = resnet_block_forward(forwardData, "layer2_block3", batchSize, dataWidths[1], channels[2], channels[2], false);
    fheonHEController.decrypt_batch_data(forwardData, printingCtxt[0], printingCtxt[1]);

    printBlock("Stage 3: 3 BasicBlocks (32->64, first stride 2)");
    forwardData = resnet_block_forward(forwardData, "layer3_block1", batchSize, dataWidths[1], channels[2], channels[3], true);
    forwardData = resnet_block_forward(forwardData, "layer3_block2", batchSize, dataWidths[2], channels[3], channels[3], false);
    forwardData = resnet_block_forward(forwardData, "layer3_block3", batchSize, dataWidths[2], channels[3], channels[3], false);
    fheonHEController.decrypt_batch_data(forwardData, printingCtxt[0], printingCtxt[1]);

    printBlock("Global Average Pool + FC + Softmax + Loss");
    forwardData = refresh(forwardData);
    forwardData = fheonTrainForwardPassController.he_forward_global_avgpool(forwardData, batchSize, dataWidths[2], channels[3], "global_avgpool");

    int fcVectorSize = batchSize; // post-globalpool, one value per image, no spatial width left
    forwardData = fheonTrainForwardPassController.he_forward_linear_multiple_outputs(forwardData, fcVectorSize, channels[3], channels[4], "layer_fc", true);
    fheonHEController.decrypt_batch_data(forwardData, printingCtxt[0], min(printingCtxt[1], batchSize));

    /** softmax by repeated squaring: 1 + x + x^2/2 is not monotonic for the negative logits (down to ~-8) */
    forwardData = fheonTrainForwardPassController.he_forward_softmax_normalized(forwardData, batchSize, logitBound);
    fheonHEController.decrypt_batch_data(forwardData, printingCtxt[0], min(printingCtxt[1], batchSize));

    printStep("Predicted Labels");
    fheonHEController.read_forward_inferenced_label_multiple_outputs(forwardData, batchSize, channels[4], predictedOutputsFile, 0);

    printStep("Loss Calculation");
    forwardData = refresh(forwardData);
    auto loss = fheonTrainBackwardPassController.cross_entropy_loss(forwardData, batchedLabels, batchSize, numClasses, taylorApproxDegree);
    cout << "  Cross-entropy loss: ";
    fheonHEController.decrypt_and_print(loss, batchSize);

    printTrainingDurations();

    /** backward pass **/
    printBlock("Backward Pass and Weight Updates");
    // bind_training_contexts(context);

    printStep("Backward - Cross-Entropy/Softmax gradient");
    auto gradInputs = fheonTrainBackwardPassController.backward_pass_cross_entropy_and_softmax_v2(forwardData, batchedLabels, batchSize,
                                                                                                   fcVectorSize, "layer_fc", gradScale);
    fheonHEController.decrypt_batch_data(gradInputs, printingCtxt[0], min(printingCtxt[1], batchSize));

    printStep("Backward - FC gradients");
    gradInputs = fheonTrainBackwardPassController.backward_pass_fully_connected_v2(gradInputs, fcVectorSize, channels[3], channels[4],
                                                                                   stepRate(), "layer_fc");
    fheonHEController.decrypt_batch_data(gradInputs, printingCtxt[0], min(printingCtxt[1], batchSize));

    printStep("Backward - Global AvgPool gradients");
    // no refresh: the FC gradient has used ~3 of the 12 levels and the log-depth pooling backward takes 3 more;
    // layer3_block3's backward refreshes its input
    gradInputs = fheonTrainBackwardPassController.backward_pass_global_avgpool_logdepth(gradInputs, batchSize, dataWidths[2]);
    fheonHEController.decrypt_batch_data(gradInputs, printingCtxt[0], printingCtxt[1]);
    print_gradient_magnitude("after the global average pooling", gradInputs, batchSize * dataSizes[2]);

    printBlock("Stage 3 Backward (reverse order)");
    // resnet_block_backward bootstraps its own input.
    gradInputs = resnet_block_backward(gradInputs, "layer3_block3", batchSize, dataWidths[2], channels[3], channels[3], false);
    gradInputs = resnet_block_backward(gradInputs, "layer3_block2", batchSize, dataWidths[2], channels[3], channels[3], false);
    gradInputs = resnet_block_backward(gradInputs, "layer3_block1", batchSize, dataWidths[1], channels[2], channels[3], true);
    fheonHEController.decrypt_batch_data(gradInputs, printingCtxt[0], printingCtxt[1]);
    print_gradient_magnitude("after stage 3", gradInputs, batchSize * dataSizes[1]);

    printBlock("Stage 2 Backward (reverse order)");
    gradInputs = resnet_block_backward(gradInputs, "layer2_block3", batchSize, dataWidths[1], channels[2], channels[2], false);
    gradInputs = resnet_block_backward(gradInputs, "layer2_block2", batchSize, dataWidths[1], channels[2], channels[2], false);
    gradInputs = resnet_block_backward(gradInputs, "layer2_block1", batchSize, dataWidths[0], channels[1], channels[2], true);
    fheonHEController.decrypt_batch_data(gradInputs, printingCtxt[0], printingCtxt[1]);
    print_gradient_magnitude("after stage 2", gradInputs, batchSize * dataSizes[0]);

    printBlock("Stage 1 Backward (reverse order)");
    gradInputs = resnet_block_backward(gradInputs, "layer1_block3", batchSize, dataWidths[0], channels[1], channels[1], false);
    
    cout << endl << endl << endl;
    printTrainingDurations();
    cout << endl << endl << endl;
    cout << "  Stage1 block3 finished" << endl;
    // no refresh here: layer1_block2's backward refreshes its input
    fheonHEController.decrypt_batch_data(gradInputs, printingCtxt[0], printingCtxt[1]);


    gradInputs = resnet_block_backward(gradInputs, "layer1_block2", batchSize, dataWidths[0], channels[1], channels[1], false);
    gradInputs = resnet_block_backward(gradInputs, "layer1_block1", batchSize, dataWidths[0], channels[1], channels[1], false);
    fheonHEController.decrypt_batch_data(gradInputs, printingCtxt[0], printingCtxt[1]);
    print_gradient_magnitude("after stage 1", gradInputs, batchSize * dataSizes[0]);


    cout << endl << endl << endl;
    printTrainingDurations();
    cout << endl << endl << endl;


    printBlock("Stem Backward");
    auto relu0ForwardAct = load_cached("layer0_relu1_channel_", channels[1]);
    scales = relu_scales::channel_scales(channels[1], relu_scales::tuneresnet20_scale("layer0"));

    // no refresh before the ReLU backward (as in resnet_block_backward): refreshed after it
    gradInputs = fheonTrainBackwardPassController.backward_pass_relu_v2(gradInputs, relu0ForwardAct, scales, polyDegree, "layer0_relu1",
                                                                        reluBoundMargin);
    gradInputs = refresh(gradInputs);
    gradInputs = fheonTrainBackwardPassController.backward_pass_batch_norm_v2(gradInputs, stemBnSize, stepRate(), "layer0_bn1");
    gradInputs = refresh(gradInputs);
    // first layer: only the weight and bias updates, no gradient for the input image
    fheonTrainBackwardPassController.backward_pass_convolution_v2(
        gradInputs, batchSize, dataWidths[0], channels[0], channels[1], kernelWidth, stepRate(), "layer0_conv1", 1, false);

    printDuration(begin_time, "Total Time (fetch + forward + backward)", false);
    cout << "\nBatch fine-tuning step completed." << endl;

    return 0;
}
