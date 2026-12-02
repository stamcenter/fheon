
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
HEController fheonHEController(context);

Ctext convolution_relu_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int &dataWidth, int &dataSize, int kernelWidth, int padding, 
                                            int striding, int inputChannels, int outputChannels, double reluScale, bool bootstrapState = true);
Ctext FClayer_relu_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int inputChannels, int outputChannels, double reluScale, int rotPosition);

int main(int argc, char *argv[]) {
    weights_folder = utils::root_path("weights/vgg16/");
    predictions_file = utils::root_path("runtime/results/vgg16/fhepredictions.txt");
    auto runtime_config = parse_runtime_args(argc, argv, DEFAULT_TEST_SIZE, INDEX_VALUE);
    int test_size = runtime_config.test_size;
    int index_value = runtime_config.index_value;

    auto begin_time = startTime();
    printWelcomeMessage();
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
    printDuration(begin_time, "Context Generation and Keys Serialization ", false);
    cout << "---------------VGG16-------------"<< to_string(test_size) << "--------------------" << endl; 
    
    /**** Read the CIFAR-10 Images and inference them */
    
    int numImages = test_size;
    int img_cols = 32;
    int img_depth = 3;
    int dataWidth = img_cols;
    int dataSize = img_depth*pow(img_cols, 2);
    vector<vector<double>> imagesData = read_images(cifar10tPath, numImages, dataSize);

    Ctext convData;
    Ptext decryptedData;
    int kernelWidth = 3; 
    int padding = 1;
    int striding = 1;
    int avgpoolSize = 2;
    vector<int> channelValues = {16, 32, 64, 128, 1024, 10};
    int rotPositions = 32;
    
    //** generate rotation keys for conv_layer 1 */
    auto conv1_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, img_depth, channelValues[0]);
    auto avgpool1_keys = fheonANNController.generate_avgpool_optimized_rotation_positions(dataWidth,channelValues[0],  avgpoolSize, avgpoolSize, false, "single_channel");
    dataWidth = dataWidth/2;

    auto conv2_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[0], channelValues[1]);
    auto avgpool2_keys = fheonANNController.generate_avgpool_optimized_rotation_positions(dataWidth, channelValues[1],  avgpoolSize, avgpoolSize);
    dataWidth = dataWidth/2;

    auto conv3_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth,  channelValues[1], channelValues[2]);
    auto conv4_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[2], channelValues[2]);
    auto avgpool3_keys = fheonANNController.generate_avgpool_optimized_rotation_positions(dataWidth, channelValues[2], avgpoolSize, avgpoolSize);
    dataWidth = dataWidth/2;

    auto conv5_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[2], channelValues[3]);
    auto avgpool4_keys = fheonANNController.generate_avgpool_optimized_rotation_positions(dataWidth, channelValues[3], avgpoolSize, avgpoolSize);
    dataWidth = dataWidth/2;

    auto conv6_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[3], channelValues[3]);
    auto conv7_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth, channelValues[3], channelValues[3]);
    auto conv8_keys = fheonANNController.generate_optimized_convolution_rotation_positions(dataWidth,  channelValues[3], channelValues[3]);
    auto avgpool5_keys = fheonANNController.generate_avgpool_optimized_rotation_positions(dataWidth, channelValues[3], avgpoolSize,  avgpoolSize, true, "multi_channels", rotPositions);
 
    /** Generate Fully Connected Keys */
    auto fc_keys = fheonANNController.generate_linear_rotation_positions(channelValues[4], rotPositions);
    /** EvalSum of the fully connected layer over its channelValues[4] inputs */
    auto fc_sum_keys = fheonANNController.generate_sum_rotation_positions(channelValues[4]);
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
    rotation_keys.push_back(avgpool2_keys);
    rotation_keys.push_back(avgpool3_keys);
    rotation_keys.push_back(avgpool4_keys);
    rotation_keys.push_back(avgpool5_keys);
    rotation_keys.push_back(fc_keys);

     /*** join all keys and generate unique values only */
    vector<int> rotation_positions =  serialize_rotation_keys(rotation_keys);
    /*********************************************** Key Generation ******************************************************************************/
    auto begin_rotkeygenerate_time = startTime();
    cout << "This is the rotation positions keys ("<< rotation_positions.size() << "): " << rotation_positions << endl;
    fheonHEController.generate_bootstrapping_and_rotation_keys(rotation_positions, heinitConfig.numSlots, "rotation_keys.bin", true, true);  /** sum_key: EvalSum keys (global pooling / linear layer) */
    printDuration(begin_rotkeygenerate_time, "Rotation KeyGen (position, gen, and load) Time", false);
    /********************************************************************************************************************************************/
    double reluScale = 20; // not in use at this time
    for (int imageIndex = index_value; imageIndex < test_size + index_value; imageIndex++) {
        auto image = imagesData[imageIndex];
        dataWidth = img_cols;
        Ctext encryptedImage = fheonHEController.encrypt_input(image);
        cout << endl << imageIndex+1 << " - image Read, Normalized and Encrypted with " << image.size() << " Elements" << endl;
        /************************************************************************************************ */
        auto inference_time = startTime();
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv1", encryptedImage, dataWidth, dataSize, kernelWidth, padding, striding, img_depth, channelValues[0], reluScale, false);
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv2", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[0], channelValues[0], reluScale, false);
        
        convData = fheonANNController.he_avgpool_optimzed(convData, dataWidth,  channelValues[0], avgpoolSize, avgpoolSize);
        
        dataWidth = dataWidth/2;
        dataSize = channelValues[0]* pow(dataWidth, 2);

        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv3", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[0], channelValues[1], reluScale, true);
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv4", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[1], channelValues[1], reluScale, true);
        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
        
        convData = fheonANNController.he_avgpool_optimzed_with_multiple_channels(convData, dataWidth,  channelValues[1], avgpoolSize, avgpoolSize);
        
        dataWidth = dataWidth/2;
        dataSize = channelValues[1]* pow(dataWidth, 2);

        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv5", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[1], channelValues[2], reluScale);
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv6", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[2], channelValues[2], reluScale);
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv7", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[2], channelValues[2], reluScale);
        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
        
        convData = fheonANNController.he_avgpool_optimzed_with_multiple_channels(convData, dataWidth,  channelValues[2], avgpoolSize, avgpoolSize);
        
        dataWidth = dataWidth/2;
        dataSize = channelValues[2]* pow(dataWidth, 2);

        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv8",  convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[2], channelValues[3], reluScale);
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv9",  convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[3], channelValues[3], reluScale);
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv10", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[3], channelValues[3], reluScale);
        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
        
        convData = fheonANNController.he_avgpool_optimzed_with_multiple_channels(convData, dataWidth,  channelValues[3], avgpoolSize, avgpoolSize);
        
        dataWidth = dataWidth/2;
        dataSize = channelValues[3]* pow(dataWidth, 2);
        
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv11", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[3], channelValues[3], reluScale);
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv12", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[3], channelValues[3], reluScale);
        convData = convolution_relu_block(fheonHEController, fheonANNController, "conv13", convData, dataWidth, dataSize, kernelWidth, padding, striding, channelValues[3], channelValues[3], reluScale);
        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
        
        convData = fheonANNController.he_globalavgpool(convData, dataWidth,  channelValues[4], avgpoolSize, rotPositions);
        
        dataWidth = dataWidth/2;
        dataSize = channelValues[3]* pow(dataWidth, 2);

        convData = FClayer_relu_block(fheonHEController, fheonANNController, "fc1", convData, channelValues[3], channelValues[4], reluScale, rotPositions);
        convData = FClayer_relu_block(fheonHEController, fheonANNController, "fc2", convData, channelValues[4], channelValues[4], reluScale, rotPositions);
        convData = FClayer_relu_block(fheonHEController, fheonANNController, "fc3", convData, channelValues[4], channelValues[5], 0, rotPositions);

        string infereMessage =  to_string(imageIndex + 1)+"  --  ";        
        printDuration(inference_time, infereMessage, false);
        decryptedData = fheonHEController.decrypt_data(convData, channelValues[4]);
        printPtextVector(decryptedData);
        fheonHEController.read_inferenced_label(convData, channelValues[5], predictions_file);
    }
    
    cout << "All predicted results printed to File." << endl;
    clear_images(imagesData, numImages);
   return 0;
}

Ctext convolution_relu_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int &dataWidth, int &dataSize, int kernelWidth, int padding, 
                                int striding, int inputChannels, int outputChannels, double reluScale, bool bootstrapState){
    printModelLayer(layer);
    string dataPath = weights_folder+layer;
    auto biasVector = load_bias(dataPath+"_bias.csv");
    auto rawKernelData = load_weights(dataPath+"_weight.csv", outputChannels, 
                        inputChannels, kernelWidth, kernelWidth);
    int inputSize = pow(dataWidth, 2);
    int kernelSize = inputSize;
    if(bootstrapState){
        encrytedVector = fheonHEController.bootstrap_function(encrytedVector, bootstrapIterations);
    }
    auto convbiasEncoded = fheonHEController.encode_bais_input(biasVector, inputSize);

    /** the plaintexts of one output channel are encoded when the convolution reaches it, at the level of its input */
    int kernelLevel = encrytedVector->GetLevel();
    auto kernelAt = [&fheonHEController, &rawKernelData, kernelSize, kernelLevel](int outCh) {
        return fheonHEController.encode_kernel_optimized(rawKernelData[outCh], kernelSize, kernelLevel);
    };
    auto conv_data = fheonANNController.he_convolution_optimized(encrytedVector, kernelAt, convbiasEncoded, dataWidth, inputChannels, outputChannels);
    
    dataWidth = (((dataWidth) + (2*padding) - (kernelWidth - 1) - 1)/striding)+1;
    dataSize = (outputChannels*pow(dataWidth, 2));

    /** Temporal relu scale for max accuracy */
    reluScale = relu_scales::vgg16_scale(layer);
    
    conv_data = fheonANNController.he_relu(conv_data, reluScale, dataSize);
    
    biasVector.clear();
    return conv_data;
}

Ctext FClayer_relu_block(HEController &fheonHEController, StandardController &fheonANNController, string layer, Ctext encrytedVector, int inputChannels, int outputChannels, double reluScale, int rotPosition){
    printModelLayer(layer);
    string dataPath = weights_folder+layer;
    auto fc_biasVector = load_bias(dataPath+"_bias.csv");
    auto fc_rawKernelData = load_fc_weights(dataPath+"_weight.csv", outputChannels, inputChannels);
    vector<Ptext> fc_kernelData;
    for(int i=0; i < outputChannels; i++){
        auto encodeWeights = fheonHEController.encode_input(fc_rawKernelData[i]);
        fc_kernelData.push_back(encodeWeights);
    }
    encrytedVector = fheonHEController.bootstrap_function(encrytedVector, bootstrapIterations);

    Ptext fcbaisVector = context->MakeCKKSPackedPlaintext(fc_biasVector, 1);
    Ctext layer_data = fheonANNController.he_linear(encrytedVector, fc_kernelData, fcbaisVector, inputChannels, outputChannels, rotPosition);
    if(reluScale != 0){
        reluScale = relu_scales::vgg16_scale(layer);
        
        layer_data = fheonANNController.he_relu(layer_data, reluScale, outputChannels);
        
    }
    
    fc_kernelData.clear();
    fc_kernelData.shrink_to_fit();
    fc_biasVector.clear();
    return layer_data;
}
