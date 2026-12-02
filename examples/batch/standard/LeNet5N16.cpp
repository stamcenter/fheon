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
#define DEFAULT_TEST_SIZE 16
#endif

#ifndef INDEX_VALUE
#define INDEX_VALUE 0
#endif
using namespace fheon;

using namespace std;

CryptoContext<DCRTPoly> context;
HEController fheonHEController(context);
/** images per batch: every ciphertext holds one channel of the 16 images */
int batchSize = 16;

/**
 * A fully connected layer of the batch: every image is a block of inputStride slots (a power of two, so the EvalSum of the
 * layer sums exactly the block) and its outputs go to a block of outputStride slots. The weight rows are repeated for every
 * image and padded with zeros, the rows past `outputs` are zero (their outputs are zero and add nothing to the next layer).
 */
struct BatchLinear {
    vector<Ptext> weights;
    Ptext bias;
};
BatchLinear load_batch_linear(const string& prefix, int outputs, int inputs, int inputStride, int outputStride, int batch) {
    auto weights = load_fc_weights(prefix + "_weight.csv", outputs, inputs);
    auto bias = load_bias(prefix + "_bias.csv");
    BatchLinear layer;
    for (int i = 0; i < outputStride; i++) {
        vector<double> row(inputStride * batch, 0.0);
        for (int b = 0; i < outputs && b < batch; b++) {
            std::copy(weights[i].begin(), weights[i].begin() + inputs, row.begin() + b * inputStride);
        }
        layer.weights.push_back(fheonHEController.encode_input(row));
    }
    vector<double> biasRow(outputStride * batch, 0.0);
    for (int b = 0; b < batch; b++) {
        std::copy(bias.begin(), bias.begin() + outputs, biasRow.begin() + b * outputStride);
    }
    layer.bias = fheonHEController.encode_input(biasRow);
    return layer;
}

int main(int argc, char *argv[]) {
    weights_folder = utils::root_path("weights/lenet5/");
    predictions_file = utils::root_path("runtime/results/lenet5/fhebatchpredictions.txt");
    auto runtime_config = parse_runtime_args(argc, argv, DEFAULT_TEST_SIZE, INDEX_VALUE);
    int test_size = runtime_config.test_size;
    int index_value = runtime_config.index_value;

    auto begin_time = startTime();
    printWelcomeMessage();
    /*** Generate the context of the project in the HEController and pass it to the SnnController */
    bool loadContext = runtime_config.load_context;
    HEController::HEConfig heinitConfig;
    /** one channel of the 16 images per ciphertext: 16 x 28 x 28 = 12544 values need 2^14 slots (2^12 slots threw in
     *  MakeCKKSPackedPlaintext) */
    heinitConfig.ringDim = 15;
    heinitConfig.numSlots = 14;
    heinitConfig.mlevelBootstrap = 12;
    heinitConfig.dcrtBits = 46;
    heinitConfig.firstMod = 50;
    heinitConfig.numDigits = 3;  /** 3 digits: smaller key-switching keys (the keys dominate the memory of this program) */
    heinitConfig.levelBudget = {4, 4};
    heinitConfig.serialize = true;
    /** EvalSum of the linear layers: the power-of-two rotations (generate_sum_rotation_positions) instead of the EvalSum
     *  keys of every power of two */
    heinitConfig.contextSumKeys = false;
    /** bootstrapping only for the full ciphertexts (generated with the rotation keys below): the context would set it up for
     *  numSlots, numSlots/2 and numSlots/4, three sets of keys and precomputations this program never uses */
    heinitConfig.contextBootstrapKeys = false;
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
    batchSize *= slotScale;
    if (slotScale > 1) {
        cout << "Security level packing: " << slotScale << "x the images per ciphertext (" << (1 << heinitConfig.numSlots) << " slots)" << endl;
    }
    context = fheonHEController.getContext();
    ANNController fheonANNController(context);
    StandardBatchController fheonANNBatchController(context);
    printDuration(begin_time, "Context Generated and Keys Serialization", false);

    vector<vector<int>> rotation_keys;
    int kernelWidth = 5;
    int poolSize = 2;
    int stride = 1;
    int paddingLen = 0;
    vector<int> imgWidth = {28, 24, 12, 8, 4};
    vector<int> channels = {1, 6, 16, 256, 120, 84, 10};
    /** slots of an image in the FC layers: 256 inputs, 120 and 84 outputs padded to 128 (EvalSum sums a power of two), 10 logits */
    vector<int> fcStrides = {channels[3], 128, 128, channels[6]};
   
    //** generate rotation keys*/
    auto conv1_keys = fheonANNBatchController.generate_convolution_batch_rotation_positions(batchSize, imgWidth[0],kernelWidth, paddingLen, stride);
    auto avg1_keys = fheonANNBatchController.generate_avgpool_batch_optimized_rotation_positions(batchSize, imgWidth[1],  poolSize, poolSize, false);
    auto conv2_keys = fheonANNBatchController.generate_convolution_batch_rotation_positions(batchSize, imgWidth[2],kernelWidth, paddingLen, stride);
    auto avg2_keys = fheonANNBatchController.generate_avgpool_batch_optimized_rotation_positions(batchSize, imgWidth[3], poolSize, poolSize, false);
    auto convert_keys = fheonANNBatchController.generate_batch_inputs_converter_rotation_positions(batchSize,  channels[2], imgWidth[4]);
    auto fc_keys = fheonANNBatchController.generate_linear_batch_rotation_positions(batchSize, {fcStrides[1], fcStrides[2], fcStrides[3]},
                                                                                    {fcStrides[0], fcStrides[1], fcStrides[2]});
    auto sum_keys = fheonANNBatchController.generate_sum_rotation_positions(fcStrides[0]);

    rotation_keys.push_back(conv1_keys);
    rotation_keys.push_back(avg1_keys);
    rotation_keys.push_back(conv2_keys);
    rotation_keys.push_back(avg2_keys);
    rotation_keys.push_back(convert_keys);
    rotation_keys.push_back(fc_keys);
    rotation_keys.push_back(sum_keys);

    cout << "Layer 1 keys (" << conv1_keys.size() << ") " << conv1_keys << endl;
    cout << "AvgPool 1 keys (" << avg1_keys.size() << ") " << avg1_keys << endl;
    cout << "Layer 2 keys (" << conv2_keys.size() << ") " << conv2_keys << endl;
    cout << "AvgPool 2 keys (" << avg2_keys.size() << ") " << avg2_keys << endl;
    cout << "Converter keys (" << convert_keys.size() << ") " << convert_keys << endl;
    cout << "FC Layers keys (" << fc_keys.size() << ") " << fc_keys << endl;
    cout << "EvalSum keys (" << sum_keys.size() << ") " << sum_keys << endl;

    /*** join all keys and generate unique values only */
    vector<int> rotation_positions =  serialize_rotation_keys(rotation_keys);    
    /*** Generate the rotation positions, generate rotation keys, and load rotation keys */
    auto begin_rotkeygen_time = startTime();
    cout << "This is the rotation positions (" << rotation_positions.size() <<"): " << rotation_positions << endl;
    /** sum_key false: the EvalSum rotations are in sum_keys (EvalSumKeyGen would add the keys of every power of two) */
    fheonHEController.generate_bootstrapping_and_rotation_keys(rotation_positions, heinitConfig.numSlots, "rotation_keys.bin", true, true);  /** sum_key: EvalSum keys (global pooling / linear layer) */
    printDuration(begin_rotkeygen_time, "Rotation KeyGen (position, gen, and load) Time", false);

    /*************************************************** Prepare Weights for the network **************************************************/
    // cout << "Load Weights" << endl;
    auto wloading_time = startTime();
    string dataPath = weights_folder;
    
    /*** 1st Convolution */
    // int inputSize = pow(imgWidth[0], 2);
    int outputSize = pow(imgWidth[1], 2);
    auto conv1_rawKernelData = load_batch_weights(dataPath+"conv1_weight.csv", channels[1], channels[0], batchSize, kernelWidth, kernelWidth);
    auto conv1_biasData = load_batch_bias(dataPath+"conv1_bias.csv", channels[1], batchSize, outputSize);
    
    /*** 2nd Convolution */
    // inputSize = pow(imgWidth[2], 2);
    outputSize = pow(imgWidth[3], 2);
    // totalOutSize = batchSize*outputSize;
    auto conv2_rawKernelData = load_batch_weights(dataPath+"conv2_weight.csv", channels[2], channels[1], batchSize, kernelWidth, kernelWidth);
    auto conv2_biasData = load_batch_bias(dataPath+"conv2_bias.csv", channels[2], batchSize, outputSize);

    /*** FC layers: every image in a block of a power-of-two size (fcStrides), padded with zeros */
    auto fc1 = load_batch_linear(dataPath+"fc1", channels[4], channels[3], fcStrides[0], fcStrides[1], batchSize);
    auto fc2 = load_batch_linear(dataPath+"fc2", channels[5], channels[4], fcStrides[1], fcStrides[2], batchSize);
    auto fc3 = load_batch_linear(dataPath+"fc3", channels[6], channels[5], fcStrides[2], fcStrides[3], batchSize);

    printDuration(wloading_time, "Weights Loading Time", false);

    /************************************************************************************************ */
     /**** Read the MNIST Images and inference them *****/
    
    /** any number of images (--test-size from --index-value on): batches of 16, the last one completed with blank images that
     *  are not reported */
    int numRuns = num_batches(test_size, batchSize);
    int endImage = index_value + test_size;
    int numImages = endImage;
    int imageSize = channels[0]*(imgWidth[0]* imgWidth[0]);
    // int reluScale = 50;
    int polyDegree = 59;
    /** one bootstrapping iteration: without a precision the second one doubles the cost and corrects nothing */
    int bootstrap_level = 1;
    vector<int> dataSizeVec;
    dataSizeVec.push_back((batchSize*pow(imgWidth[1], 2)));
    dataSizeVec.push_back((batchSize*pow(imgWidth[3], 2)));
    dataSizeVec.push_back(batchSize*fcStrides[1]);
    dataSizeVec.push_back(batchSize*fcStrides[2]);

    
    /*** Read MNIST images ***/
    unsigned char** mnistData = read_mnist_images(mnistPath, numImages, imageSize);
    vector<double> readImage;
    
     
    
    

    // Flatten batch images into one contiguous buffer
    std::vector<unsigned char> batchBuffer(batchSize * imageSize);

    for(int idx=0; idx<numRuns; idx++){
        int imgIdx = index_value + idx*batchSize; 
        for (int b = 0; b < batchSize; b++) {
            if (imgIdx + b < endImage) {
                unsigned char* image = mnistData[imgIdx + b]; 
                copy(image, image + imageSize, batchBuffer.begin() + b * imageSize);
            } else {
                std::fill(batchBuffer.begin() + b * imageSize, batchBuffer.begin() + (b + 1) * imageSize, 0);
            }
        }
        vector<double> readImage = read_multi_mnist_images(batchBuffer.data(), batchSize, imageSize);
        Ctext encryptedImage = fheonHEController.encrypt_input(readImage);
        vector<Ctext> encryptedInputs = {encryptedImage};
        // encryptedImages.push_back(encryptedImage);
        cout << endl << imgIdx+1  << " to " << imgIdx+batchSize << " - (" << readImage.size() << " elements) images Read, Normalized and Encrypt"<< endl;

        /************************************************************************************************ */
        /****** 1ST Conv Layer */
        auto inference_time = startTime();
        
        printModelLayer("Layer", 1);
        auto convData = fheonANNBatchController.he_batch_convolution(fheonHEController, encryptedInputs, conv1_rawKernelData, conv1_biasData, batchSize, imgWidth[0], channels[0], channels[1], kernelWidth, paddingLen, stride);
        

        auto scalingVals = relu_scales::channel_scales(channels[1], relu_scales::lenet5_scale("conv1"));

        
        convData = fheonANNBatchController.he_batch_relu(convData, scalingVals, channels[1], dataSizeVec[0], polyDegree);
        convData = fheonANNBatchController.he_optimzed_batch_avgPool(convData, batchSize, imgWidth[1], channels[1], poolSize, poolSize);
        

        /****** 2ND Conv Layer */
        
        printModelLayer("Layer", 2);
        convData = fheonANNBatchController.he_batch_convolution(fheonHEController, convData, conv2_rawKernelData, conv2_biasData, batchSize, imgWidth[2], channels[1], channels[2], kernelWidth, paddingLen, stride);
        

        convData = fheonHEController.batch_bootstrap_function(convData, channels[2], bootstrap_level);
        scalingVals = relu_scales::channel_scales(channels[2], relu_scales::lenet5_scale("conv2"));

        
        convData = fheonANNBatchController.he_batch_relu(convData, scalingVals, channels[2], dataSizeVec[1], polyDegree);
        
        convData = fheonHEController.batch_bootstrap_function(convData, channels[2], bootstrap_level);

        
        convData = fheonANNBatchController.he_optimzed_batch_avgPool(convData, batchSize, imgWidth[3], channels[2], poolSize, poolSize);
        

        /****** FC Layers: one image at a time (he_batch_linear_memory_efficient), he_batch_linear would hold the
         *  batchSize x outputSize sums of a layer at once */
        auto fcData = fheonANNBatchController.he_batch_inputs_converter(convData, batchSize, channels[2], imgWidth[4]);
        printModelLayer("Layer", 3);
        
        fcData = fheonANNBatchController.he_batch_linear_memory_efficient(fcData, fc1.weights, fc1.bias, batchSize, fcStrides[0], fcStrides[1]);
        

        fcData = fheonHEController.bootstrap_function(fcData, bootstrap_level);
        double reluScale = relu_scales::lenet5_scale("fc1");

        
        fcData = fheonANNController.he_relu(fcData, reluScale, dataSizeVec[2], polyDegree);
        
        printModelLayer("Layer", 4);
        fcData = fheonANNBatchController.he_batch_linear_memory_efficient(fcData, fc2.weights, fc2.bias, batchSize, fcStrides[1], fcStrides[2]);
        

        fcData = fheonHEController.bootstrap_function(fcData, bootstrap_level);
        reluScale = relu_scales::lenet5_scale("fc2");

        
        printModelLayer("Layer", 5);
        fcData = fheonANNController.he_relu(fcData, reluScale, dataSizeVec[3], polyDegree);
        fcData = fheonANNBatchController.he_batch_linear_memory_efficient(fcData, fc3.weights, fc3.bias, batchSize, fcStrides[2], fcStrides[3]);
        
        
        

        string infereMessage = "Batch Size ("+ to_string(batchSize) +") -- Total Run Time for Images " + to_string(imgIdx + 1) + " - " +  to_string(imgIdx+1+batchSize);  
        printDuration(inference_time, infereMessage, false);
        auto predictions = fheonHEController.report_batch_labels(fcData, batchSize, channels[6], imgIdx, std::min(batchSize, endImage - imgIdx), predictions_file);

        cout << "Batch Predictions: " << predictions << endl;
    }

    
    cout << "All predicted results printed to File." << endl;
    clear_mnist_images(mnistData, numImages);
    return 0;
 
}
