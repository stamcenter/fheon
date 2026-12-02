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
 * @file ReluScales.h
 * @brief Fixed ReLU scales of the example models.
 *
 * The scale of a ReLU is the bound of its polynomial approximation: he_relu(x, scale) evaluates ReLU(x / scale) on
 * [-1, 1] and scales back, so every |x| must stay below it. Each value is the largest |pre-activation| of that ReLU over
 * the training and test sets of the model's dataset, +5%, rounded up (ResNet: to an integer, VGG: to 0.1).
 *
 * LeNet-5, MLP, ResNet-20 and VGG-11 come from the ml-inference submissions, which use the same weights. VGG-16,
 * ResNet-34 and the fine-tuned ResNet-20 were computed the same way from weights/ (ResNet-34 over the CIFAR-100 test set
 * only, the training set not being available). The same computation reproduces the ml-inference values of ResNet-20 and
 * VGG-11 exactly (python/compute_relu_scales.py).
 *
 * They replace reading the bound from the decrypted activations (read_scaling_value), which needed the secret key in
 * the middle of the inference.
 */

#pragma once

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace fheon {
namespace relu_scales {

/** MNIST: conv1, conv2, fc1, fc2 */
inline const std::vector<double> lenet5 = {11, 9, 8, 10};
/** MNIST: fc1, fc2 */
inline const std::vector<double> mlp = {10, 13};
/** CIFAR-10: layer0, then relu1 and relu2 of every block (stages of 3 blocks) */
inline const std::vector<double> resnet20 = {
    9,                                      // layer0
    19, 15,   11, 16,   7, 16,              // layer1 blocks 1-3
    8, 13,    5, 15,    6, 17,              // layer2 blocks 1-3
    7, 13,    8, 42,    3, 48};             // layer3 blocks 1-3
/** the fine-tuned ResNet-20 (ResNet20FineTune, weights/tuneresnet20): a different network, with batch norm on the statistics
 *  of each batch of 16 (training mode). Its bounds are those of the pretrained weights over the CIFAR-10 training and test
 *  sets in batches of 16; one fine-tuning step moves the weights only slightly (the ReLUs also take reluBoundMargin).
 *  layer2_block3 relu1 is always 0 (its batch norm gamma and beta are 0): bound 1 */
inline const std::vector<double> tuneresnet20 = {
    5,                                      // layer0
    3, 6,     5, 7,     5, 7,               // layer1 blocks 1-3
    4, 6,     5, 10,    1, 10,              // layer2 blocks 1-3
    5, 7,     4, 8,     4, 16};             // layer3 blocks 1-3
/** CIFAR-100: layer0, then relu1 and relu2 of every block (stages of 3, 4, 6 and 3 blocks) */
inline const std::vector<double> resnet34 = {
    5,                                                  // layer0
    8, 8,     7, 9,     10, 13,                         // layer1 blocks 1-3
    7, 14,    7, 14,    6, 16,    6, 20,                // layer2 blocks 1-4
    7, 13,    6, 15,    5, 21,    4, 21,    4, 21,    3, 18,    // layer3 blocks 1-6
    9, 22,    4, 22,    6, 37};                         // layer4 blocks 1-3
/** CIFAR-10: conv1 - conv8, fc1, fc2 */
inline const std::vector<double> vgg11 = {
    14.3, 22.6, 12.8, 9.6, 6.1, 7.6, 5.3, 10.2,
    13.1, 15.6};
/** CIFAR-10: conv1 - conv13, fc1, fc2 */
inline const std::vector<double> vgg16 = {
    12.9, 15.5, 11.8, 9.8, 7.4, 9.2, 8.0, 10.0, 8.4, 5.8, 5.4, 5.9, 12.8,
    9.3, 16.1};

/** scale of a ResNet ReLU: "layer0..." or relu 1 / 2 of "layer<stage>_block<block>..." */
inline double resnet(const std::vector<double>& scales, const std::vector<int>& blocksPerStage, const std::string& layer, int relu = 1) {
    if (layer.rfind("layer0", 0) == 0) return scales[0];
    int stage = 0, block = 0;
    if (std::sscanf(layer.c_str(), "layer%d_block%d", &stage, &block) != 2 || stage < 1 || stage > static_cast<int>(blocksPerStage.size())
        || block < 1 || block > blocksPerStage[stage - 1] || (relu != 1 && relu != 2)) {
        throw std::invalid_argument("relu_scales::resnet: no ReLU scale for " + layer + " (relu " + std::to_string(relu) + ")");
    }
    int index = 1;
    for (int s = 1; s < stage; s++) index += 2 * blocksPerStage[s - 1];
    return scales[index + 2 * (block - 1) + (relu - 1)];
}
inline double resnet20_scale(const std::string& layer, int relu = 1) { return resnet(resnet20, {3, 3, 3}, layer, relu); }
inline double resnet34_scale(const std::string& layer, int relu = 1) { return resnet(resnet34, {3, 4, 6, 3}, layer, relu); }
inline double tuneresnet20_scale(const std::string& layer, int relu = 1) { return resnet(tuneresnet20, {3, 3, 3}, layer, relu); }

/** scale of a VGG / LeNet / MLP ReLU: "conv<i>" (the i-th convolution) or "fc<i>" (the i-th fully connected layer) */
inline double layered(const std::vector<double>& scales, int numConvs, const std::string& layer, const char* model) {
    int i = 0;
    if (std::sscanf(layer.c_str(), "conv%d", &i) == 1 && i >= 1 && i <= numConvs) return scales[i - 1];
    if (std::sscanf(layer.c_str(), "fc%d", &i) == 1 && i >= 1 && numConvs + i <= static_cast<int>(scales.size())) return scales[numConvs + i - 1];
    throw std::invalid_argument(std::string("relu_scales::") + model + ": no ReLU scale for " + layer);
}
inline double vgg11_scale(const std::string& layer) { return layered(vgg11, 8, layer, "vgg11"); }
inline double vgg16_scale(const std::string& layer) { return layered(vgg16, 13, layer, "vgg16"); }
inline double lenet5_scale(const std::string& layer) { return layered(lenet5, 2, layer, "lenet5"); }
inline double mlp_scale(const std::string& layer) { return layered(mlp, 0, layer, "mlp"); }

/** for the integer scales of the batch ReLU (he_batch_relu): rounded up, so the bound never shrinks */
inline int ceil_scale(double scale) { return static_cast<int>(std::ceil(scale)); }
inline std::vector<int> channel_scales(int channels, double scale) { return std::vector<int>(channels, ceil_scale(scale)); }

}  // namespace relu_scales
}  // namespace fheon
