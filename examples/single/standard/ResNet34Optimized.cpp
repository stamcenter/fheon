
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

vector<int> slotsValues = {14, 14, 14, 14, 14};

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
    vector<int> channelValues = {16, 32, 64, 128, 100};
    int rotPositions = 16;
    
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
    
    auto avgpool1_keys = fheonANNController.generate_avgpool_optimized_rotation_positions(dataWidth,  channelValues[3], avgpoolSize, avgpoolSize, true);
    auto fc_keys = fheonANNController.generate_linear_rotation_positions(channelValues[4], rotPositions);
    /** EvalSum of the fully connected layer over its channelValues[3] inputs */
    auto fc_sum_keys = fheonANNController.generate_sum_rotation_positions(channelValues[3]);
    fc_keys.insert(fc_keys.end(), fc_sum_keys.begin(), fc_sum_keys.end());
    /************************************************************************************************ */
    vector<vector<int>> rkeys_layer1, rkeys_layer2, rkeys_layer3, rkeys_layer4,  fc_layer;

    rkeys_layer1.push_back(conv1_keys);
    rkeys_layer1.push_back(conv2_keys);
    rkeys_layer1.push_back(conv3_keys);
    
    rkeys_layer2.push_back(conv4_keys);
    rkeys_layer2.push_back(conv5_keys);

    rkeys_layer3.push_back(conv6_keys);
    rkeys_layer3.push_back(conv7_keys);

    rkeys_layer4.push_back(conv8_keys);

    fc_layer.push_back(avgpool1_keys);
    fc_layer.push_back(fc_keys);

    /********************************************************************************************************************************************/
    /*** join all keys and generate unique values only */
    vector<int> serkeys_layer1 = serialize_rotation_keys(rkeys_layer1); 
    vector<int> serkeys_layer2 = serialize_rotation_keys(rkeys_layer2);
    vector<int> serkeys_layer3 = serialize_rotation_keys(rkeys_layer3);
    vector<int> serkeys_layer4 = serialize_rotation_keys(rkeys_layer4);
    vector<int> serkeys_fc_layer = serialize_rotation_keys(fc_layer);
    // /*********************************************** Key Generation ******************************************************************************/
    auto begin_rotkeygenerate_time = startTime();
    cout << "Layer 1 keys (" << serkeys_layer1.size() << ") " << serkeys_layer1 << endl;
    cout << "Layer 2 keys (" << serkeys_layer2.size() << ") " << serkeys_layer2 << endl;
    cout << "Layer 3 keys (" << serkeys_layer3.size() << ") " << serkeys_layer3 << endl;
    cout << "Layer 4 keys (" << serkeys_layer4.size() << ") " << serkeys_layer4 << endl;
    cout << "FC keys (" << serkeys_fc_layer.size() << ") " << serkeys_fc_layer << endl;

    fheonHEController.generate_bootstrapping_and_rotation_keys(serkeys_layer1, slotsValues[0], "layer1.bin", true, false);
    fheonHEController.clear_context(slotsValues[0]);
    
    fheonHEController.generate_bootstrapping_and_rotation_keys(serkeys_layer2, slotsValues[1], "layer2.bin", true, false);
    fheonHEController.clear_context(slotsValues[1]);
    
    fheonHEController.generate_bootstrapping_and_rotation_keys(serkeys_layer3, slotsValues[2], "layer3.bin", true, false);
    fheonHEController.clear_context(slotsValues[2]);

    fheonHEController.generate_bootstrapping_and_rotation_keys(serkeys_layer4, slotsValues[3], "layer4.bin", true, false);
    fheonHEController.clear_context(slotsValues[3]);

    /** no bootstrapping after the fully connected keys are loaded: rotation keys only */
    fheonHEController.generate_rotation_keys(serkeys_fc_layer, "fc_layer.bin", true, true);  /** sum_key: EvalSum keys (global pooling / linear layer) */
    fheonHEController.clear_context(slotsValues[4]);

    printDuration(begin_rotkeygenerate_time, "Rotation KeyGen Time", false);
    /********************************************************************************************************************************************/
    int reluScale = 10;
    for (int imageIndex = index_value; imageIndex < test_size + index_value; imageIndex++) {
        dataWidth = img_cols;
        dataSize = img_depth*pow(dataWidth, 2);
        auto image = imagesData[imageIndex];
        Ctext encryptedImage = fheonHEController.encrypt_input(image);
        cout << endl << imageIndex+1 << " - image Read, Normalized and Encrypted with " << image.size() << " Elements" << endl;
        /************************************************************************************************ */
        fheonHEController.clear_context(slotsValues[4]);
        context = fheonHEController.read_evaluation_keys(context, "layer1.bin");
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
        fheonHEController.clear_context(slotsValues[3]);
        context = fheonHEController.read_evaluation_keys(context, "fc_layer.bin");
        convData->SetSlots(1 << slotsValues[4]);

        convData = fheonANNController.he_globalavgpool(convData, dataWidth,  channelValues[3], avgpoolSize, rotPositions);
        
        convData = FClayer_block(fheonHEController, fheonANNController, "layer_fc", convData, channelValues[3], channelValues[4], rotPositions);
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
        string in_layer;
        int slotIndex;
        encrytedVector = fheonHEController.bootstrap_function(encrytedVector, bootstrapIterations);
        auto doubleResults = double_shortcut_convolution_block(fheonHEController, fheonANNController, layer, encrytedVector, dataWidth, dataSize, inputChannels, outputChannels);
       
        dataWidth = dataWidth/2;
        dataSize = (outputChannels*pow(dataWidth, 2));
        convData = doubleResults[0]->Clone();
        shortcut_convData =  doubleResults[1]->Clone();

        if(layer == "layer2_block1"){
            in_layer = "layer2.bin";
            slotIndex = 1;
        }
        else if(layer == "layer3_block1"){
            in_layer = "layer3.bin";
            slotIndex = 2;
        }
        else{
            in_layer = "layer4.bin";
            slotIndex = 3;
        }

        fheonHEController.clear_context(slotsValues[slotIndex-1]);
        context = fheonHEController.read_evaluation_keys(context, in_layer);
        fheonANNController.setContext(context);

        convData->SetSlots(1 << slotsValues[slotIndex]);
        shortcut_convData->SetSlots(1 << slotsValues[slotIndex]);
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
