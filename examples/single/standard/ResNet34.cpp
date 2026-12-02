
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
#include "fheon/inference/StandardController.h"
#include "ReluScales.h"

#ifndef DEFAULT_TEST_SIZE
#define DEFAULT_TEST_SIZE 100
#endif

#ifndef INDEX_VALUE
#define INDEX_VALUE 0
#endif
using namespace fheon;

using namespace std;

/** a single bootstrapping iteration: without a precision, the second iteration of EvalBootstrap
 *  doubles the cost and uses one more level without correcting anything */
const int bootstrapIterations = 1;
HEContext context;
Ctext convolution_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int &dataWidth, int &dataSize, int kernelWidth, int padding, 
    int striding, int inputChannels, int outputChannels, int reluScale, bool bootstrapState);
Ctext shortcut_convolution_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int &dataWidth, int &dataSize, int inputChannels, int outputChannels);
Ctext resnet_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int &dataWidth, int &dataSize,
    int inputChannels, int outputChannels, int reluScale, int bootstrapState, bool shortcutConv);
Ctext FClayer_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int inputChannels, int outputChannels, int rotPosition);
vector<Ctext> double_shortcut_convolution_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext &encrytedVector, int &dataWidth, int &dataSize, int inputChannels, int outputChannels);

int main(int argc, char *argv[]) {
    weights_folder = utils::root_path("weights/resnet34/");
    predictions_file = utils::root_path("runtime/results/resnet34/fhepredictions.txt");
    auto runtime_config = parse_runtime_args(argc, argv, DEFAULT_TEST_SIZE, INDEX_VALUE);
    int test_size = runtime_config.test_size;
    int index_value = runtime_config.index_value;

    auto begin_time = startTime();
    printWelcomeMessage();
    HEController fheonHEController(context);
    bool loadContext = runtime_config.load_context;
    HEController::HEConfig heinitConfig;
    heinitConfig.ringDim = 15;
    heinitConfig.numSlots = 14;
    heinitConfig.mlevelBootstrap = 10;  /** one bootstrapping iteration leaves the levels the two iterations left with 11 */
    heinitConfig.dcrtBits = 50;
    heinitConfig.firstMod = 54;
    heinitConfig.numDigits = 4;
    heinitConfig.levelBudget = {4, 4};
    heinitConfig.serialize = true;
    /** the bootstrapping keys and the EvalSum rotations are generated with the layer keys */
    heinitConfig.contextBootstrapKeys = false;
    heinitConfig.contextSumKeys = false;
    if (!runtime_config.keys_folder.empty()) {
        heinitConfig.keysFolder = runtime_config.keys_folder;
    }
    fheonHEController.load_context(heinitConfig, loadContext);
    context = fheonHEController.getContext();
    StandardController fheonANNController(context);
    printDuration(begin_time, loadContext ? "Context Loaded" : "Context Generated and Keys Serialization", false);
    cout << "---------------RESNET34-------------"<< to_string(test_size) << "--------------------" << endl; 
    
    /**** Read the CIFAR-10 Images and inference them */
    
    int numImages = test_size + index_value;
    int img_cols = 32;
    int img_depth = 3;
    int dataWidth = img_cols;
    int dataSize = img_depth*pow(img_cols, 2);
    /** trained on CIFAR-100 (fine labels), like ResNet34Diagonal and ResNet34Pipeline */
    vector<vector<double>> imagesData = read_images(cifar100tPath, numImages, dataSize);

    Ctext convData;
    Ptext decryptedData;
    int kernelWidth = 3;
    int padding = 1;
    int striding = 1;
    int avgpoolSize = 4;
    int rotPositions = 16;
    vector<int> channelValues = {16, 32, 64, 128, 100};
    
    //** generate rotation keys for conv_layer 1 */
    auto conv1_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, img_depth, channelValues[0]);
    auto conv2_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[0], channelValues[0]);
    auto conv3_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[0], channelValues[1], 2);
    dataWidth = dataWidth/2;

    auto conv4_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[1], channelValues[1]);
    auto conv5_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[1], channelValues[2], 2);
    dataWidth = dataWidth/2;
    auto conv6_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[2], channelValues[2]);
    auto conv7_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[2], channelValues[3], 2);
    dataWidth = dataWidth/2;
    auto conv8_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[3], channelValues[3]);
    
    auto avgpool1_keys = fheonANNController.generate_avgpool_optimized_rotation_positions(dataWidth, channelValues[3], avgpoolSize, avgpoolSize, true);
    auto fc_keys = fheonANNController.generate_linear_rotation_positions(channelValues[4], rotPositions);
    /** EvalSum of the fully connected layer over its channelValues[3] inputs */
    auto fc_sum_keys = fheonANNController.generate_sum_rotation_positions(channelValues[3]);
    fc_keys.insert(fc_keys.end(), fc_sum_keys.begin(), fc_sum_keys.end());
    /************************************************************************************************ */
    vector<vector<int>> rotation_keys;
    rotation_keys.push_back(conv1_keys);
    rotation_keys.push_back(conv2_keys);
    rotation_keys.push_back(conv3_keys);
    rotation_keys.push_back(conv4_keys);
    rotation_keys.push_back(conv5_keys);
    rotation_keys.push_back(conv6_keys);
    rotation_keys.push_back(conv7_keys);
    rotation_keys.push_back(conv8_keys);
    rotation_keys.push_back(avgpool1_keys);
    rotation_keys.push_back(fc_keys);

     /*** join all keys and generate unique values only */
    vector<int> rotation_positions =  serialize_rotation_keys(rotation_keys);
    /*********************************************** Key Generation ******************************************************************************/
    auto begin_rotkeygenerate_time = startTime();
    cout << "This is the rotation positions keys ("<< rotation_positions.size() << "): " << rotation_positions << endl;
    fheonHEController.generate_bootstrapping_and_rotation_keys(rotation_positions, heinitConfig.numSlots, "rotation_keys.bin", true, true);  /** sum_key: EvalSum keys (global pooling / linear layer) */
    printDuration(begin_rotkeygenerate_time, "Rotation KeyGen (position, gen, and load) Time", false);
    /********************************************************************************************************************************************/
    int reluScale = 10;
    for (int imageIndex = index_value; imageIndex < test_size + index_value; imageIndex++) {
        dataWidth = img_cols;
        dataSize = img_depth*pow(dataWidth, 2);
        auto image = imagesData[imageIndex];
        Ctext encryptedImage = fheonHEController.encrypt_input(image);
        cout << endl << imageIndex+1 << " - image Read, Normalized and Encrypted with " << image.size() << " Elements" << endl;
        /************************************************************************************************ */
        
        auto inference_time = startTime();
        convData = convolution_block(fheonHEController, fheonANNController, "layer0_conv1", encryptedImage, dataWidth, dataSize, kernelWidth, padding, striding, img_depth, channelValues[0], reluScale, false);
        dataSize = channelValues[0]*pow(dataWidth, 2);
        reluScale = relu_scales::ceil_scale(relu_scales::resnet34_scale("layer0"));
        convData = fheonANNController.he_relu(convData, reluScale, dataSize, 59);
        
        convData = resnet_block(fheonHEController, fheonANNController, "layer1_block1", convData, dataWidth, dataSize, channelValues[0], channelValues[0], reluScale, true, false);
        convData = resnet_block(fheonHEController, fheonANNController, "layer1_block2", convData, dataWidth, dataSize, channelValues[0], channelValues[0], reluScale, true, false);
        convData = resnet_block(fheonHEController, fheonANNController, "layer1_block3", convData, dataWidth, dataSize, channelValues[0], channelValues[0], reluScale, true, false);
        
        convData = resnet_block(fheonHEController, fheonANNController, "layer2_block1", convData, dataWidth, dataSize, channelValues[0], channelValues[1], reluScale, true, true);
        convData = resnet_block(fheonHEController, fheonANNController, "layer2_block2", convData, dataWidth, dataSize, channelValues[1], channelValues[1], reluScale, true, false);
        convData = resnet_block(fheonHEController, fheonANNController, "layer2_block3", convData, dataWidth, dataSize, channelValues[1], channelValues[1], reluScale, true, false);
        convData = resnet_block(fheonHEController, fheonANNController, "layer2_block4", convData, dataWidth, dataSize, channelValues[1], channelValues[1], reluScale, true, false);
        
        convData = resnet_block(fheonHEController, fheonANNController,  "layer3_block1", convData, dataWidth, dataSize, channelValues[1], channelValues[2], reluScale, true, true);
        convData = resnet_block(fheonHEController, fheonANNController,  "layer3_block2", convData, dataWidth, dataSize, channelValues[2], channelValues[2], reluScale, true, false);
        convData = resnet_block(fheonHEController, fheonANNController,  "layer3_block3", convData, dataWidth, dataSize, channelValues[2], channelValues[2], reluScale, true, false);
        convData = resnet_block(fheonHEController, fheonANNController,  "layer3_block4", convData, dataWidth, dataSize, channelValues[2], channelValues[2], reluScale, true, false);
        convData = resnet_block(fheonHEController, fheonANNController,  "layer3_block5", convData, dataWidth, dataSize, channelValues[2], channelValues[2], reluScale, true, false);
        convData = resnet_block(fheonHEController, fheonANNController,  "layer3_block6", convData, dataWidth, dataSize, channelValues[2], channelValues[2], reluScale, true, false);

        convData = resnet_block(fheonHEController, fheonANNController, "layer4_block1", convData, dataWidth, dataSize, channelValues[2], channelValues[3], reluScale, true, true);
        convData = resnet_block(fheonHEController, fheonANNController, "layer4_block2", convData, dataWidth, dataSize, channelValues[3], channelValues[3], reluScale, true, false);
        convData = resnet_block(fheonHEController, fheonANNController, "layer4_block3", convData, dataWidth, dataSize, channelValues[3], channelValues[3], reluScale, true, false);

        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
        
        convData = fheonANNController.he_globalavgpool(convData, dataWidth,  channelValues[3], avgpoolSize, rotPositions);

        convData = FClayer_block(fheonHEController, fheonANNController, "layer_fc", convData, channelValues[3], channelValues[4], rotPositions);

        string infereMessage =  to_string(imageIndex + 1)+"  --  "; 
        printDuration(inference_time, infereMessage, false);
        decryptedData = fheonHEController.decrypt_data(convData, channelValues[4]);
        printPtextVector(decryptedData);
        fheonHEController.read_inferenced_label(convData, channelValues[3], predictions_file);
    }
    
    cout << "All predicted results printed to File." << endl;
    clear_images(imagesData, numImages);
   return 0;
}

Ctext shortcut_convolution_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int &dataWidth, int &dataSize, int inputChannels, int outputChannels){
    string dataPath = weights_folder+layer;
    auto biasVector = load_bias(dataPath+"_bias.csv");
    auto  rawKernelData = load_fc_weights(dataPath+"_weight.csv",  outputChannels, inputChannels);
    int width_sq = pow(dataWidth, 2);
    vector<Ptext> kernelData;
    for(int i=0; i < outputChannels; i++){
        auto encodeWeights = fheonHEController.encode_shortcut_kernel(rawKernelData[i], width_sq);
        kernelData.push_back(encodeWeights);
    }

    auto biasVectorEncoded = fheonHEController.encode_bais_input(biasVector, width_sq, 1);
    auto conv_data = fheonANNController.he_shortcut_convolution(encrytedVector, kernelData, biasVectorEncoded, dataWidth, inputChannels, outputChannels);
    biasVector.clear();
    return conv_data;
}
Ctext convolution_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int &dataWidth, int &dataSize, int kernelWidth, int padding, 
                                int striding, int inputChannels, int outputChannels, int reluScale, bool bootstrapState){
    if (layer.find("block") == std::string::npos && layer.find("_conv") == std::string::npos) { printModelLayer(layer); }
    string dataPath = weights_folder+layer;
    auto biasVector = load_bias(dataPath+"_bias.csv");
    auto rawKernelData = load_weights(dataPath+"_weight.csv", outputChannels, inputChannels, kernelWidth, kernelWidth);
    int width_sq = pow(dataWidth, 2);
    int encode_level = encrytedVector->GetLevel();
    int kernelSize = width_sq;
    auto biasVectorEncoded = fheonHEController.encode_bais_input(biasVector, width_sq, encode_level);
    
    /** the plaintexts of one output channel are encoded when the convolution reaches it, at the level of its input */
    int kernelLevel = encrytedVector->GetLevel();
    auto kernelAt = [&fheonHEController, &rawKernelData, kernelSize, kernelLevel](int outCh) {
        return fheonHEController.encode_kernel_optimized(rawKernelData[outCh], kernelSize, kernelLevel);
    };
    auto conv_data = fheonANNController.he_convolution_optimized(encrytedVector, kernelAt, biasVectorEncoded, dataWidth, inputChannels, outputChannels, striding);

    biasVector.clear();
    return conv_data;
}

vector<Ctext> double_shortcut_convolution_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext &encrytedVector, int &dataWidth, int &dataSize, int inputChannels, int outputChannels){
    
    string dataPath = weights_folder+layer;
    int width_sq = pow(dataWidth, 2);
    int width_out_sq = pow((dataWidth/2), 2);
    int kernelWidth = 3;
    
    /*** convolution data */
    auto biasVector = load_bias(dataPath+"_conv1_bias.csv");
    auto rawKernelData = load_weights(dataPath+"_conv1_weight.csv", outputChannels, inputChannels, kernelWidth, kernelWidth);
    int kernelSize = width_sq;
 
    /*** shortcut data */
    auto shortcutbiasVector = load_bias(dataPath+"_shortcut_bias.csv");
    auto  shortcutrawKernelData = load_fc_weights(dataPath+"_shortcut_weight.csv",  outputChannels, inputChannels);
   
    /*** Bias vectors */
    auto biasVectorEncoded = fheonHEController.encode_bais_input(biasVector, width_out_sq);
	auto shortcutbiasVectorEncoded = fheonHEController.encode_bais_input(shortcutbiasVector, width_out_sq);

    /** the plaintexts of one output channel are encoded when the convolution reaches it, at the level of its input */
    int kernelLevel = encrytedVector->GetLevel();
    auto kernelAt = [&fheonHEController, &rawKernelData, kernelSize, kernelLevel](int outCh) {
        return fheonHEController.encode_kernel_optimized(rawKernelData[outCh], kernelSize, kernelLevel);
    };
    auto shortcutAt = [&fheonHEController, &shortcutrawKernelData, kernelSize, kernelLevel](int outCh) {
        return fheonHEController.encode_bais_input(shortcutrawKernelData[outCh], kernelSize, kernelLevel);
    };
    auto returnedCiphers = fheonANNController.he_convolution_and_shortcut_optimized_with_multiple_channels(encrytedVector, kernelAt, shortcutAt, biasVectorEncoded, shortcutbiasVectorEncoded, dataWidth, inputChannels, outputChannels);

    rawKernelData.clear();
    rawKernelData.shrink_to_fit();
    biasVector.clear();

    shortcutrawKernelData.clear();
    shortcutrawKernelData.shrink_to_fit();
    shortcutbiasVector.clear();
    return returnedCiphers;
}

Ctext resnet_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int &dataWidth, int &dataSize,
                 int inputChannels, int outputChannels, int reluScale, int bootstrapState, bool shortcutConv){
    printModelLayer(layer);
    int kernelWidth = 3; 
    int padding = 1;
    int striding = 1;
    int polyDeg = 59;
    Ctext shortcut_convData = encrytedVector;
    Ctext convData;
    
    if(shortcutConv){
        encrytedVector = fheonHEController.bootstrap_function(encrytedVector, bootstrapIterations);
        auto doubleResults = double_shortcut_convolution_block(fheonHEController, fheonANNController, layer, encrytedVector, dataWidth, dataSize, inputChannels, outputChannels);
        convData = doubleResults[0];
        shortcut_convData = doubleResults[1];
        dataWidth = dataWidth/2;
        dataSize = (outputChannels*pow(dataWidth, 2));
    }
    else{
        convData = convolution_block(fheonHEController, fheonANNController, layer+"_conv1", encrytedVector, dataWidth, dataSize, kernelWidth, padding, striding, inputChannels, outputChannels, reluScale, bootstrapState);
    }
    if(bootstrapState){
        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
    }

    reluScale = relu_scales::ceil_scale(relu_scales::resnet34_scale(layer, 1));
    
    convData = fheonANNController.he_relu(convData, reluScale, dataSize, polyDeg);

    auto second_convData = convolution_block(fheonHEController, fheonANNController, layer+"_conv2", convData, dataWidth, dataSize, kernelWidth, padding, striding, outputChannels, outputChannels, reluScale, bootstrapState);
    Ctext sum_convData = fheonANNController.he_sum_two_ciphertexts(second_convData, shortcut_convData);
    sum_convData = fheonHEController.bootstrap_function(sum_convData, bootstrapIterations);

    reluScale = relu_scales::ceil_scale(relu_scales::resnet34_scale(layer, 2));
    
    sum_convData = fheonANNController.he_relu(sum_convData, reluScale, dataSize, polyDeg);

    return sum_convData;
}

Ctext FClayer_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int inputChannels, int outputChannels, int rotPosition){
    printModelLayer(layer);
    string dataPath = weights_folder+layer;
    auto fc_biasVector = load_bias(dataPath+"_bias.csv");
    auto fc_rawKernelData = load_fc_weights(dataPath+"_weight.csv", outputChannels, inputChannels);
    vector<Ptext> fc_kernelData;
    for(int i=0; i < outputChannels; i++){
        auto encodeWeights = fheonHEController.encode_input(fc_rawKernelData[i]);
        fc_kernelData.push_back(encodeWeights);
    }
	Ptext encodedbaisVector = context->MakeCKKSPackedPlaintext(fc_biasVector, 1,  encrytedVector->GetLevel());

    Ctext layer_data = fheonANNController.he_linear(encrytedVector, fc_kernelData, encodedbaisVector, inputChannels, outputChannels, rotPosition);
    
    fc_kernelData.clear();
    fc_kernelData.shrink_to_fit();
    fc_biasVector.clear();
    return layer_data;
}
