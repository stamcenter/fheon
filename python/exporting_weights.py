
# ***********************************************************************************************************************
# MIT License
# Copyright (c) 2025 Secure, Trusted and Assured Microelectronics, Arizona State University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# ***********************************************************************************************************************

## This file serves as an example demonstrating how to export model weights from a trained PyTorch model for use with FHEON.
## This is how all weights used in the FHEON examples where exported

import torch
import os
import csv
import torch.nn as nn
from  mlp.mlpModel import SimpleMLP
from resnet20Model import ResNet20 

def fold_batch_norm(model: nn.Module, data_path):
    """
    Fold BatchNorm layers into Conv layers, then save the weights and biases
    of each layer into separate CSV files in the specified `data_path`.
    """
    if not os.path.exists(data_path):
        os.makedirs(data_path)  # Create the directory if it doesn't exist

    conv_module = None
    bn_next = False

    conv_module = None
    linear_module = None
    bn_next_conv = False
    bn_next_linear = False

    model.eval()

    fc_counter = 1
    prev_linear = None
    prev_linear_name = None
    for index, (name, module) in enumerate(model.named_modules()):
        # Identify Conv2d layers and handle BatchNorm2d folding
        if isinstance(module, nn.Conv2d):
            bn_next_conv = True
            conv_module = module
        if isinstance(module, nn.BatchNorm2d) and bn_next_conv:
            bn_next_conv = False

            gamma = module.weight.data
            beta = module.bias.data
            mean = module.running_mean
            var = module.running_var
            epsilon = module.eps
            with torch.no_grad():
                conv_module.weight.data = conv_module.weight.data * (gamma / torch.sqrt(var + epsilon)).view(-1, 1, 1, 1)

                if ".bn" in name:
                    name_to_save = name.replace(".bn", "_conv")
                elif ".shortcut_bn" in name:
                    name_to_save = name.replace(".shortcut_bn", "_shortcut")
                elif "bn1" in name:
                    name_to_save = name.replace("bn1", "layer0_conv1")
                else:
                    name_to_save = name

                weights_filename = os.path.join(data_path, f'{name_to_save}_weight.csv')
                print(f'weight name: {weights_filename}')
                clean_data = conv_module.weight.data.cpu().numpy() if hasattr(conv_module.weight.data, 'numpy') else conv_module.weight.data
                with open(weights_filename, mode='w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerows(clean_data.flatten().reshape(1, -1))

                if conv_module.bias is not None:
                    conv_module.bias.data = (gamma * (conv_module.bias.data - mean) / torch.sqrt(var + epsilon)) + beta
                    biases_filename = os.path.join(data_path, f'{name_to_save}_bias.csv')
                    print(f'bias name: {biases_filename}')
                    clean_bias_data = conv_module.bias.cpu().numpy() if hasattr(conv_module.bias, 'numpy') else conv_module.bias
                    with open(biases_filename, mode='w', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerows(clean_bias_data.flatten().reshape(1, -1))
                else:
                    biases_filename = os.path.join(data_path, f'{name_to_save}_bias.csv')
                    print(f'bias name: {biases_filename}')
                    conv_module.bias = nn.Parameter((gamma * (-mean) / torch.sqrt(var + epsilon)) + beta)
                    clean_bias_data = conv_module.bias.cpu().numpy() if hasattr(conv_module.bias, 'numpy') else conv_module.bias
                    with open(biases_filename, mode='w', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerows(clean_bias_data.flatten().reshape(1, -1))
            conv_module = None

        # Identify Linear layers and handle BatchNorm1d folding
        if isinstance(module, nn.Linear):
            # Defer exporting until we know if a BatchNorm1d follows
            if prev_linear is not None:
                # Export previous Linear if not followed by BatchNorm1d
                name_to_save = f'fc{fc_counter}_'
                fc_weights_filename = os.path.join(data_path, f'{name_to_save}weight.csv')
                fc_bias_filename = os.path.join(data_path, f'{name_to_save}bias.csv')
                print(f'{name_to_save} weights name: {fc_weights_filename}')
                print(f'{name_to_save} bias name: {fc_bias_filename}')
                clean_weights_data = prev_linear.weight.data.cpu().numpy() if hasattr(prev_linear.weight.data, 'numpy') else prev_linear.weight.data
                clean_bias_data = prev_linear.bias.data.cpu().numpy() if hasattr(prev_linear.bias.data, 'numpy') else prev_linear.bias.data
                with open(fc_weights_filename, mode='w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerows(clean_weights_data.flatten().reshape(1, -1))
                with open(fc_bias_filename, mode='w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerows(clean_bias_data.flatten().reshape(1, -1))
                fc_counter += 1
            prev_linear = module
            prev_linear_name = name
            bn_next_linear = True
            linear_module = module
        if isinstance(module, nn.BatchNorm1d) and bn_next_linear:
            bn_next_linear = False

            gamma = module.weight.data
            beta = module.bias.data
            mean = module.running_mean
            var = module.running_var
            epsilon = module.eps
            with torch.no_grad():
                # Fold BatchNorm1d into Linear weights and bias
                linear_module.weight.data = linear_module.weight.data * (gamma / torch.sqrt(var + epsilon)).view(-1, 1)
                if linear_module.bias is not None:
                    linear_module.bias.data = (gamma * (linear_module.bias.data - mean) / torch.sqrt(var + epsilon)) + beta
                else:
                    linear_module.bias = nn.Parameter((gamma * (-mean) / torch.sqrt(var + epsilon)) + beta)

                # Save folded weights and bias with enumerated fcX_ name
                name_to_save = f'fc{fc_counter}_'
                weights_filename = os.path.join(data_path, f'{name_to_save}weight.csv')
                biases_filename = os.path.join(data_path, f'{name_to_save}bias.csv')
                print(f'FC weight name: {weights_filename}')
                print(f'FC bias name: {biases_filename}')
                clean_weights_data = linear_module.weight.data.cpu().numpy() if hasattr(linear_module.weight.data, 'numpy') else linear_module.weight.data
                clean_bias_data = linear_module.bias.data.cpu().numpy() if hasattr(linear_module.bias.data, 'numpy') else linear_module.bias.data
                with open(weights_filename, mode='w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerows(clean_weights_data.flatten().reshape(1, -1))
                with open(biases_filename, mode='w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerows(clean_bias_data.flatten().reshape(1, -1))
            linear_module = None
            prev_linear = None
            prev_linear_name = None
            fc_counter += 1

        # No-op here: handled above when a new Linear is encountered

    # After loop, if last layer is Linear and not followed by BatchNorm1d, export it
    if prev_linear is not None:
        name_to_save = f'fc{fc_counter}_'
        fc_weights_filename = os.path.join(data_path, f'{name_to_save}weight.csv')
        fc_bias_filename = os.path.join(data_path, f'{name_to_save}bias.csv')
        print(f'{name_to_save} weights name: {fc_weights_filename}')
        print(f'{name_to_save} bias name: {fc_bias_filename}')
        clean_weights_data = prev_linear.weight.data.cpu().numpy() if hasattr(prev_linear.weight.data, 'numpy') else prev_linear.weight.data
        clean_bias_data = prev_linear.bias.data.cpu().numpy() if hasattr(prev_linear.bias.data, 'numpy') else prev_linear.bias.data
        with open(fc_weights_filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(clean_weights_data.flatten().reshape(1, -1))
        with open(fc_bias_filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(clean_bias_data.flatten().reshape(1, -1))

    print("BatchNorm folded into Conv/FC layers and weights/biases saved to CSV.")
    return replace_bn_with_identity(model)

# Standalone function to replace all BatchNorm layers with Identity layers
def replace_bn_with_identity(model):
    """
    Replaces all BatchNorm layers in the model with Identity layers.
    This is done after folding BatchNorm into Conv/FC layers.
    """
    for name, module in model.named_children():
        if isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d) or isinstance(module, nn.BatchNorm3d):
            # Replace with Identity layer
            setattr(model, name, nn.Identity())
        else:
            # Recursively handle nested submodules
            replace_bn_with_identity(module)
    return model


model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'simple_mlp_2026-05-21.pth')  # Path to the trained model file
weights_path = './../weights/basicmlp/'  # Directory to save the weights and biases


# load resnet20 weights
# channel_values = [16, 32, 64]
# num_classes = 10
# model = ResNet20(channel_values, num_classes)

# load mlp weights
model = SimpleMLP()  # Replace with your actual model class

model.load_state_dict(torch.load(model_path), strict=False)
model.eval()

fake_data = torch.rand((1, 28, 28))
print(model(fake_data))
model = fold_batch_norm(model, weights_path)
print(model(fake_data))
