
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
#define DEFAULT_TEST_SIZE 250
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

int main(int argc, char *argv[]) {
    weights_folder = utils::root_path("weights/lenet5/");
    predictions_file = utils::root_path("runtime/results/lenet5/fhepredictions.txt");
    auto runtime_config = parse_runtime_args(argc, argv, DEFAULT_TEST_SIZE, INDEX_VALUE);
    int test_size = runtime_config.test_size;
    int index_value = runtime_config.index_value;

    auto begin_time = startTime();
    printWelcomeMessage();
    bool loadContext = runtime_config.load_context;
    HEController::HEConfig heinitConfig;
    heinitConfig.ringDim = 13;
    heinitConfig.numSlots = 12;
    heinitConfig.mlevelBootstrap = 10;  /** one bootstrapping iteration leaves the levels the two iterations left with 11 */
    heinitConfig.dcrtBits = 46;
    heinitConfig.firstMod = 50;
    /** 2 key-switching digits: smaller rotation keys */
    heinitConfig.numDigits = 2;
    heinitConfig.levelBudget = {4, 4};
    heinitConfig.serialize = true;
    /** the bootstrapping keys and the EvalSum rotations are generated with the rotation keys */
    heinitConfig.contextBootstrapKeys = false;
    heinitConfig.contextSumKeys = false;
    if (!runtime_config.keys_folder.empty()) {
        heinitConfig.keysFolder = runtime_config.keys_folder;
    }
    fheonHEController.load_context(heinitConfig, loadContext);
    context = fheonHEController.getContext();
    StandardController fheonANNController(context);
    printDuration(begin_time, "Context Generated and Keys Serialization", false);

    vector<vector<int>> rotation_keys;
    int kernelWidth = 5;
    int poolSize = 2;
    int stride = 1;
    int paddingLen = 0;
    int rotPositions = 8;
    vector<int> imgWidth = {28, 24, 12, 8, 4};
    vector<int> channels = {1, 6, 16, 256, 120, 84, 10};
   
    //** generate rotation keys*/
    auto conv1_keys = fheonANNController.generate_convolution_rotation_positions(imgWidth[0], channels[0], channels[1],  kernelWidth, paddingLen, stride);
    auto avg1_keys = fheonANNController.generate_avgpool_optimized_rotation_positions(imgWidth[1], channels[1],  poolSize, poolSize, false, "single_channel");
    auto conv2_keys = fheonANNController.generate_convolution_rotation_positions(imgWidth[2], channels[1], channels[2], kernelWidth, paddingLen, stride);
    auto avg2_keys = fheonANNController.generate_avgpool_optimized_rotation_positions(imgWidth[3],channels[2], poolSize, poolSize, false, "single_channel");
    auto fc_keys = fheonANNController.generate_linear_rotation_positions(channels[4], rotPositions);
    auto sum_keys = fheonANNController.generate_sum_rotation_positions(channels[3]);
    
    rotation_keys.push_back(conv1_keys);
    rotation_keys.push_back(avg1_keys);
    rotation_keys.push_back(conv2_keys);
    rotation_keys.push_back(avg2_keys);
    rotation_keys.push_back(fc_keys);
    rotation_keys.push_back(sum_keys);

    /*** join all keys and generate unique values only */
    vector<int> rotation_positions =  serialize_rotation_keys(rotation_keys);
    
    /*** Generate the rotation positions, generate rotation keys, and load rotation keys */
    auto begin_rotkeygenerate_time = startTime();
    cout << "This is the rotation positions (" << rotation_positions.size() <<"): " << rotation_positions << endl;
    fheonHEController.generate_bootstrapping_and_rotation_keys(rotation_positions, heinitConfig.numSlots, "rotation_keys.bin", true, true);  /** sum_key: EvalSum keys (global pooling / linear layer) */
    printDuration(begin_rotkeygenerate_time, "Rotation KeyGen (position, gen, and load) Time", false);
    /*************************************************** Prepare Weights for the network **************************************************/
    /*** 1st Convolution */
    auto wloading_time = startTime();
    string dataPath = weights_folder;

    auto conv1_biasVector = load_bias(dataPath+"conv1_bias.csv");
    auto conv1_rawKernelData = load_weights(dataPath+"conv1_weight.csv", channels[1], channels[0], kernelWidth, kernelWidth);
    int conv1WidthSq = pow(imgWidth[0], 2);
    vector<vector<Ptext>> conv1_kernelData;
    for(int i=0; i<channels[1]; i++){
        auto encodeKernel = fheonHEController.encode_kernel(conv1_rawKernelData[i], conv1WidthSq);
        conv1_kernelData.push_back(encodeKernel);
    }
    auto conv1biasEncoded = fheonHEController.encode_bais_input(conv1_biasVector, (imgWidth[1] * imgWidth[1]));
    
    auto conv2_rawKernelData = load_weights(dataPath+"conv2_weight.csv", channels[2], channels[1], kernelWidth, kernelWidth);
    auto conv2_biasVector = load_bias(dataPath+"conv2_bias.csv");
    int conv2WidthSq = pow(imgWidth[2], 2);
    vector<vector<Ptext>> conv2_kernelData;
    for(int i=0; i<channels[2]; i++){
        auto encodeKernel = fheonHEController.encode_kernel(conv2_rawKernelData[i], conv2WidthSq);
        conv2_kernelData.push_back(encodeKernel);
    }
    auto conv2biasEncoded = fheonHEController.encode_bais_input(conv2_biasVector, (imgWidth[3]* imgWidth[3]));

     /*** first fully layer connected kernel and bias */
    auto fc1_biasVector = load_bias(dataPath+"fc1_bias.csv");
    auto fc1_rawKernelData = load_fc_weights(dataPath+"fc1_weight.csv", channels[4], channels[3]);
    vector<Ptext> fc1_kernelData;
    for(int i=0; i < channels[4]; i++){
        auto encodeWeights = fheonHEController.encode_input(fc1_rawKernelData[i]);
        fc1_kernelData.push_back(encodeWeights);
    }
    Ptext fc1baisVector = context->MakeCKKSPackedPlaintext(fc1_biasVector, 1);
    
     /*** second fully layer connected weights and bias */
    auto fc2_biasVector = load_bias(dataPath+"fc2_bias.csv");
    auto fc2_rawKernelData = load_fc_weights(dataPath+"fc2_weight.csv", channels[5], channels[4]);
    vector<Ptext> fc2_kernelData;
    for(int i=0; i<channels[5]; i++){
        auto encodeWeights = fheonHEController.encode_input(fc2_rawKernelData[i]);
        fc2_kernelData.push_back(encodeWeights);
    }
    Ptext fc2baisVector = context->MakeCKKSPackedPlaintext(fc2_biasVector, 1);

     /*** third fully layer connected weights and bias */
    auto fc3_biasVector = load_bias(dataPath+"fc3_bias.csv");
    auto fc3_rawKernelData = load_fc_weights(dataPath+"fc3_weight.csv", channels[6], channels[5]);
    vector<Ptext> fc3_kernelData;
    for(int i=0; i<channels[6]; i++){
        auto encodeWeights = fheonHEController.encode_input(fc3_rawKernelData[i]);
        fc3_kernelData.push_back(encodeWeights);
    }
    Ptext fc3baisVector = context->MakeCKKSPackedPlaintext(fc3_biasVector, 1);

    printDuration(wloading_time, "Weights Loading Time", false);

    /************************************************************************************************ */
     /**** Read the MNIST Images and inference them */
    
    int numImages = 1;
    int imageSize = channels[0]*(imgWidth[0]* imgWidth[0]);
    int numtoShow = test_size+index_value;
    double reluScale = relu_scales::lenet5_scale("conv1");
    vector<int> dataSizeVector;
    dataSizeVector.push_back((channels[1]*pow(imgWidth[1], 2)));
    dataSizeVector.push_back((channels[2]*pow(imgWidth[3], 2)));
    
    /*** Read MNIST images ***/
    unsigned char** mnistData = read_mnist_images(mnistPath, numImages, imageSize);
    vector<double> readImage;

    for (int imageIndex = index_value; imageIndex < numtoShow; imageIndex++) {
        unsigned char* image = mnistData[imageIndex];
        readImage = read_single_mnist_image(image, imageSize);
        Ctext encryptedImage = fheonHEController.encrypt_input(readImage);
        cout << endl << imageIndex+1 << " - image Read, Normalized and Encrypt"<< endl;
        /************************************************************************************************ */
        /***** The first Convolution Layer takes  image=(1,28,28), kernel=(6,1,5,5) 
         * stride=1, pooling=0 output= (6,24,24) = 3456 vals */
        auto inference_time = startTime();
        
        printModelLayer("Layer", 1);
        auto convData = fheonANNController.he_convolution(encryptedImage, conv1_kernelData, conv1biasEncoded, imgWidth[0], channels[0], channels[1], kernelWidth);
        
        reluScale = relu_scales::lenet5_scale("conv1");

        convData = fheonANNController.he_relu(convData, reluScale, dataSizeVector[0]);
        convData = fheonANNController.he_avgpool_optimzed(convData, imgWidth[1], channels[1], poolSize, poolSize);
        
        /*** Second Conv2d Layer input = (6,12,12), kernel=(16,6,5,5) 
         * striding =1, padding = 0 output = (16,8,8) ***/
        printModelLayer("Layer", 2);
        convData = fheonANNController.he_convolution(convData, conv2_kernelData, conv2biasEncoded, imgWidth[2],channels[1], channels[2], kernelWidth);
        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
        
        reluScale = relu_scales::lenet5_scale("conv2");
        convData = fheonANNController.he_relu(convData, reluScale, dataSizeVector[1]);
        
        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
        cout << "ReLU Scale 2: " << reluScale << endl; 

        convData = fheonANNController.he_avgpool_optimzed(convData, imgWidth[3], channels[2], poolSize, poolSize);
        
        /*** fully connected layers */
        reluScale = relu_scales::lenet5_scale("fc1");
        printModelLayer("Layer", 3);
        convData = fheonANNController.he_linear(convData, fc1_kernelData, fc1baisVector, channels[3], channels[4], rotPositions);
        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
        cout << "ReLU Scale 3: " << reluScale << endl; 

        convData = fheonANNController.he_relu(convData, reluScale, channels[4]);
        printModelLayer("Layer", 4);
        convData = fheonANNController.he_linear(convData, fc2_kernelData, fc2baisVector, channels[4], channels[5], rotPositions);
        convData = fheonHEController.bootstrap_function(convData, bootstrapIterations);
        reluScale = relu_scales::lenet5_scale("fc2");
        cout << "ReLU Scale 4: " << reluScale << endl; 

        convData = fheonANNController.he_relu(convData, reluScale, channels[5]);
        printModelLayer("Layer", 5);
        convData = fheonANNController.he_linear(convData, fc3_kernelData, fc3baisVector, channels[5], channels[6], rotPositions);

        string infereMessage = "Total Run Time for Image " + to_string(imageIndex + 1);  
        printDuration(inference_time, infereMessage, false);
        fheonHEController.read_inferenced_label(convData, channels[6], predictions_file);
    }
    
    cout << "All predicted results printed to File." << endl;
    clear_mnist_images(mnistData, numImages);
   return 0;
 
}
