from datetime import date
import os
import sys
import argparse
import random
import torch
import torch.nn as nn

# Add workspace python dir to sys.path to allow importing from utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.cifar10_loader import (
    read_batch_cifar10_images,
    read_batched_cifar10_labels,
    convert_input_data,
)


def batch_norm_forward(x, gamma, beta, label=""):
    """Per-channel BatchNorm forward, matching he_forward_batch_norm: each
    channel is normalized over its *entire* width (mean/var over the whole
    batch*spatial vector, not just the batch dimension), then scaled/shifted
    by learnable per-channel gamma/beta: out = gamma * (x-mean)/std + beta.

    Built out-of-place (torch.stack instead of in-place `x[i] = ...`) so it
    doesn't corrupt the autograd graph of the tensor feeding in — `x` is
    itself the previous layer's output and needs its own gradient intact.

    variance/std use unbiased=False (population variance, divide by N): C++'s
    he_forward_batch_norm computes varVal via EvalSum(...)*scaler with
    scaler=1/inputSize (see src/training/TrainForwardPassController.cpp), not the
    N-1 Bessel-corrected estimator PyTorch's .var()/.std() default to. The
    gap is tiny in magnitude (sqrt(N/(N-1)), ~1e-4 for N in the thousands)
    but is a real, needless mismatch against the actual C++ formula rather
    than approximation noise.
    """
    channels = []
    for i in range(x.size(0)):
        channel_data = x[i]
        mean = channel_data.mean()
        variance = channel_data.var(unbiased=False)
        std = channel_data.std(unbiased=False)
        print(f'{label}Channel {i} - mean: {mean.item():.4f},  variance: {variance.item():.4f},  std: {std.item():.4f} ')
        normalized = (channel_data - mean) / std if std != 0 else (channel_data - mean)
        channels.append(gamma[i] * normalized + beta[i])
    return torch.stack(channels, dim=0)


def cross_entropy_loss(encryptedInputs, labels, batchSize, numClasses):
    # Use PyTorch CrossEntropyLoss.
    # Expect `encryptedInputs` to be logits with shape (batchSize, numClasses).
    criterion = nn.CrossEntropyLoss()

    # If inputs were provided as a list of tensors, stack them into a tensor.
    if isinstance(encryptedInputs, list):
        encryptedInputs = torch.stack(encryptedInputs)

    encryptedInputs = encryptedInputs.float()

    # Handle inputs given as (numClasses, batchSize) i.e. 10x256 by transposing.
    if encryptedInputs.dim() == 2:
        if encryptedInputs.size(0) == numClasses and encryptedInputs.size(1) == batchSize:
            encryptedInputs = encryptedInputs.t()

    # Ensure final shape is (batchSize, numClasses); otherwise create random logits.
    if not (encryptedInputs.dim() == 2 and encryptedInputs.size(0) == batchSize and encryptedInputs.size(1) == numClasses):
        print(f"Warning: Expected encryptedInputs shape (batchSize, numClasses) = ({batchSize}, {numClasses}), but got {encryptedInputs.shape}. Generating random logits for testing.")
        encryptedInputs = torch.randn(batchSize, numClasses)

    return criterion(encryptedInputs, labels)


def main():
    parser = argparse.ArgumentParser(description='Test FHEON Training Controller')
    parser.add_argument('--number_of_samples', type=int, default=256, help='Number of samples to test')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for testing')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of classes for classification')
    parser.add_argument('--poly_degree', type=int, default=59, help='Polynomial degree for approximation')
    parser.add_argument('--data_path', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets', 'exported_samples'), help='Path to CIFAR-10 exported bin samples')
    
    args = parser.parse_args()

    # Check if batch size is a divisor of the number of samples
    if args.number_of_samples % args.batch_size != 0:
        parser.error(f"number_of_samples ({args.number_of_samples}) must be divisible by batch_size ({args.batch_size})")
    
    # Load actual CIFAR-10 images and labels
    desired_batch = args.batch_size
    print(f"Reading {desired_batch} actual CIFAR-10 images from {args.data_path}...")
    batched_images = read_batch_cifar10_images(args.data_path, 0, desired_batch, normalize=True)
    labels_list = read_batched_cifar10_labels(args.data_path, 0, desired_batch)

    # Reshape input data matching the C++ layout (channels=3, input_size=1024)
    input_channels = 3
    input_size = 1024
    reshaped_images = convert_input_data(batched_images, desired_batch, input_channels, input_size)

    encryptedInputs = torch.tensor(reshaped_images, dtype=torch.float32)
    labels = torch.tensor(labels_list, dtype=torch.long)

    print(f'Loaded encrypted inputs with shape (channels x (batch * size)): {encryptedInputs.shape}')
    print(f'Loaded labels with shape: {labels.shape}')
    print(f'Labels: {labels}')
    print(f'Encrypted inputs (first channel, first 5 elements):\n {encryptedInputs[0, :16]}')
    print(f'\n')

    # Reshape input to standard PyTorch format: (batch, channels, height, width)
    h = int(input_size ** 0.5)
    w = h
    conv_input = encryptedInputs.view(input_channels, desired_batch, h, w).permute(1, 0, 2, 3)

    # Define weight and bias for testing
    import math
    out_channels = 16
    kernel_size = 3
    stride = 1
    padding = 1
    
    weight = torch.zeros(out_channels, input_channels, kernel_size, kernel_size)
    limit = math.sqrt(6.0 / (input_channels * 9.0))
    counter = 1
    for out_c in range(out_channels):
        for in_c in range(input_channels):
            for k in range(9):
                r = k // 3
                c = k % 3
                weight[out_c, in_c, r, c] = math.sin(counter) * limit
                counter += 1
    bias = torch.zeros(out_channels)
    weight.requires_grad_(True)
    bias.requires_grad_(True)

    # Perform convolution
    conv_output = torch.conv2d(conv_input, weight=weight, bias=bias, stride=stride, padding=padding)

    # Reshape output back to C++ layout: (out_channels, batch * out_height * out_width)
    convData = conv_output.permute(1, 0, 2, 3).reshape(out_channels, -1)
    print(f'Standard PyTorch Conv2d outputs shape: {convData.shape}')
    print(f'Standard PyTorch outputs (first channel, first 16 elements):\n {convData[0, :16].tolist()}')
    print(f'Standard PyTorch outputs (second channel, first 16 elements):\n {convData[1, :16].tolist()}')
    print(f'Standard PyTorch outputs (third channel, first 16 elements):\n {convData[2, :16].tolist()}')
    print(f'\n')

    # FHE Simulated cyclic convolution
    print("Simulating FHE cyclic boundary wrap-around convolution...")
    reshaped_input = conv_input.permute(1, 0, 2, 3).reshape(input_channels, -1)
    offsets = [
        -w - 1, -w, -w + 1,
        -1,      0,  1,
        w - 1,   w,  w + 1
    ]
    fhe_sim_output = torch.zeros(out_channels, desired_batch * h * w)
    for out_c in range(out_channels):
        for in_c in range(input_channels):
            for k in range(9):
                r = k // 3
                c = k % 3
                w_val = weight[out_c, in_c, r, c]
                rotated = torch.roll(reshaped_input[in_c], shifts=-offsets[k], dims=0)
                fhe_sim_output[out_c] += rotated * w_val
        fhe_sim_output[out_c] += bias[out_c]
    fhe_sim_output.retain_grad()  # Conv0 output / ReLU0 input — for backward_pass_relu comparison

    print(f'FHE Simulated outputs (first channel, first 16 elements):\n {fhe_sim_output[0, :16].tolist()}')
    print(f'FHE Simulated outputs (second channel, first 16 elements):\n {fhe_sim_output[1, :16].tolist()}')
    print(f'FHE Simulated outputs (third channel, first 16 elements):\n {fhe_sim_output[2, :16].tolist()}')
    print(f'\n')

    # Apply ReLU Layer
    print("Applying ReLU layer...")
    relu_output = torch.clamp(fhe_sim_output, min=0.0)
    relu_output.retain_grad()  # ReLU0 output / AvgPool0 input — for backward_pass_avgpool comparison
    print(f'ReLU outputs (first channel, first 16 elements):\n {relu_output[0, :16].tolist()}')
    print(f'ReLU outputs (second channel, first 16 elements):\n {relu_output[1, :16].tolist()}')
    print(f'ReLU outputs (third channel, first 16 elements):\n {relu_output[2, :16].tolist()}')
    print(f'\n')

    # Apply Average Pooling Layer
    print("Applying Average Pooling layer...")
    # Reshape relu_output back to standard PyTorch format: (batch, channels, height, width)
    # relu_output shape is (out_channels, desired_batch * h * w)
    relu_reshaped = relu_output.view(out_channels, desired_batch, h, w).permute(1, 0, 2, 3)
    avgpool = nn.AvgPool2d(kernel_size=2, stride=2)
    pool_output = avgpool(relu_reshaped)
    # Reshape back to C++ layout: (channels, batch * out_height * out_width)
    pool_output_cpp = pool_output.permute(1, 0, 2, 3).reshape(out_channels, -1)
    pool_output_cpp.retain_grad()  # AvgPool0 output / Conv1 input — for backward_pass_convolution comparison

    print(f'AvgPool outputs (first channel, first 16 elements):\n {pool_output_cpp[0, :16].tolist()}')
    print(f'AvgPool outputs (second channel, first 16 elements):\n {pool_output_cpp[1, :16].tolist()}')
    print(f'AvgPool outputs (third channel, first 16 elements):\n {pool_output_cpp[2, :16].tolist()}')
    print(f'\n')

    # ----------------- BLOCK 2: Conv1 -> BN1 -> ReLU1 -> AvgPool1 -----------------
    print("----------------- BLOCK 2: Conv1 -> BN1 -> ReLU1 -> AvgPool1 -----------------")
    
    # 1. Conv1 (cyclic convolution)
    h1, w1 = 16, 16
    out_channels1 = 16
    in_channels1 = 16
    
    # Initialize Conv1 weights and biases deterministically
    weight1 = torch.zeros(out_channels1, in_channels1, 3, 3)
    limit1 = math.sqrt(6.0 / (in_channels1 * 9.0))
    for out_c in range(out_channels1):
        for in_c in range(in_channels1):
            for k in range(9):
                r = k // 3
                c = k % 3
                weight1[out_c, in_c, r, c] = math.sin(counter) * limit1
                counter += 1
    bias1 = torch.zeros(out_channels1)
    weight1.requires_grad_(True)
    bias1.requires_grad_(True)

    # Re-shape pool_output_cpp to standard PyTorch format: (batch, channels, height, width)
    # pool_output_cpp has shape (16, 4096)
    conv1_input = pool_output_cpp.view(in_channels1, desired_batch, h1, w1).permute(1, 0, 2, 3)
    
    print("Simulating Conv1 cyclic boundary wrap-around convolution...")
    fhe_sim_output1 = torch.zeros(out_channels1, desired_batch * h1 * w1)
    reshaped_input1 = conv1_input.permute(1, 0, 2, 3).reshape(in_channels1, -1)
    offsets1 = [
        -w1 - 1, -w1, -w1 + 1,
        -1,       0,   1,
        w1 - 1,   w1,  w1 + 1
    ]
    for out_c in range(out_channels1):
        for in_c in range(in_channels1):
            for k in range(9):
                r = k // 3
                c = k % 3
                w_val = weight1[out_c, in_c, r, c]
                rotated = torch.roll(reshaped_input1[in_c], shifts=-offsets1[k], dims=0)
                fhe_sim_output1[out_c] += rotated * w_val
        fhe_sim_output1[out_c] += bias1[out_c]
    fhe_sim_output1.retain_grad()  # Conv1 output / BN1 input — for backward_pass_batch_norm comparison

    print(f'Conv1 outputs (first channel, first 16 elements):\n {fhe_sim_output1[0, :16].tolist()}')
    print(f'Conv1 outputs (second channel, first 16 elements):\n {fhe_sim_output1[1, :16].tolist()}')
    print(f'\n')

    # 2. BN1 (Batch Normalization 1) — learnable gamma1/beta1, matching
    # he_forward_batch_norm's learned scale/bias (initialized to 1/0, same as
    # the C++ side's fresh-init fallback via init_ones/init_zeros).
    print("Applying BN1 layer...")
    gamma1 = torch.ones(out_channels1, requires_grad=True)
    beta1 = torch.zeros(out_channels1, requires_grad=True)
    bn1_output = batch_norm_forward(fhe_sim_output1, gamma1, beta1, label="BN1 ")
    bn1_output.retain_grad()  # BN1 output / ReLU1 input — for backward_pass_relu comparison
    print(f'BN1 outputs (first channel, first 16 elements):\n {bn1_output[0, :16].tolist()}')
    print(f'\n')

    # 3. ReLU1
    print("Applying ReLU1 layer...")
    relu1_output = torch.clamp(bn1_output, min=0.0)
    relu1_output.retain_grad()  # ReLU1 output / AvgPool1 input — for backward_pass_avgpool comparison
    print(f'ReLU1 outputs (first channel, first 16 elements):\n {relu1_output[0, :16].tolist()}')
    print(f'\n')

    # 4. AvgPool1
    print("Applying AvgPool1 layer...")
    relu1_reshaped = relu1_output.view(out_channels1, desired_batch, h1, w1).permute(1, 0, 2, 3)
    avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2)
    pool1_output = avgpool1(relu1_reshaped)
    pool1_output_cpp = pool1_output.permute(1, 0, 2, 3).reshape(out_channels1, -1)
    pool1_output_cpp.retain_grad()  # AvgPool1 output / FC1 input — for backward_pass_fully_connected comparison
    print(f'AvgPool1 outputs (first channel, first 16 elements):\n {pool1_output_cpp[0, :16].tolist()}')
    print(f'\n')

    # ----------------- BLOCK 3: FC1 -> BN2 -> ReLU2 -----------------
    print("----------------- BLOCK 3: FC1 -> BN2 -> ReLU2 -----------------")

    # 1. FC1 — he_forward_linear_multiple_outputs gives each (input channel,
    # output neuron) pair its own distinct weight (a real dense layer), then
    # broadcasts that scalar across the whole channel ciphertext (every pixel
    # of every image, desired_batch*64 = 1024 values) since it never collapses
    # the spatial dimension. Mirror both: a distinct weight per (in_c, out_c),
    # full-width data, no slicing.
    out_channels_fc1 = 16
    in_channels_fc1 = 16
    fc_vector_size = pool1_output_cpp.shape[1]  # desired_batch * 8 * 8 = 1024

    # Initialize FC1 weights and biases deterministically — one distinct
    # weight per (out_c, in_c) pair, matching he_forward_linear_multiple_outputs's
    # per-(input channel, output neuron) weight file layout. Bias is one
    # scalar per output neuron (broadcast across the width), matching
    # backward_pass_fully_connected's biasGradSum, which sums the incoming
    # gradient down to a single scalar and applies it uniformly.
    fc1_weights = torch.zeros(out_channels_fc1, in_channels_fc1)
    limit_fc1 = math.sqrt(6.0 / in_channels_fc1)
    for out_c in range(out_channels_fc1):
        for in_c in range(in_channels_fc1):
            fc1_weights[out_c, in_c] = math.sin(counter) * limit_fc1
            counter += 1
    fc1_biases = torch.zeros(out_channels_fc1)
    fc1_weights.requires_grad_(True)
    fc1_biases.requires_grad_(True)

    # Forward pass through FC1 (full width, matching he_forward_linear_multiple_outputs)
    fc1_output = torch.zeros(out_channels_fc1, fc_vector_size)
    for out_c in range(out_channels_fc1):
        for in_c in range(in_channels_fc1):
            fc1_output[out_c] += pool1_output_cpp[in_c] * fc1_weights[out_c, in_c]
        fc1_output[out_c] += fc1_biases[out_c]
    fc1_output.retain_grad()  # FC1 output / BN2 input — for backward_pass_batch_norm comparison

    print(f'FC1 outputs (first channel, first 16 elements):\n {fc1_output[0, :16].tolist()}')
    print(f'FC1 outputs (second channel, first 16 elements):\n {fc1_output[1, :16].tolist()}')
    print(f'\n')

    # 2. BN2 — learnable gamma2/beta2, mean/var over the whole channel
    # (matches he_forward_batch_norm, which sums over the full `inputSize`
    # slots passed to it).
    print("Applying BN2 layer...")
    gamma2 = torch.ones(out_channels_fc1, requires_grad=True)
    beta2 = torch.zeros(out_channels_fc1, requires_grad=True)
    bn2_output = batch_norm_forward(fc1_output, gamma2, beta2, label="BN2 ")
    bn2_output.retain_grad()  # BN2 output / ReLU2 input — for backward_pass_relu comparison

    print(f'BN2 outputs (first channel, first 16 elements):\n {bn2_output[0, :16].tolist()}')
    print(f'\n')

    # 3. ReLU2
    print("Applying ReLU2 layer...")
    relu2_output = torch.clamp(bn2_output, min=0.0)
    relu2_output.retain_grad()  # ReLU2 output / FC2 input — for backward_pass_fully_connected comparison
    print(f'ReLU2 outputs (first channel, first 16 elements):\n {relu2_output[0, :16].tolist()}')
    print(f'\n')

    # ----------------- BLOCK 4: FC2 -> Loss -----------------
    print("----------------- BLOCK 4: FC2 -> Loss -----------------")

    # 1. FC2 (same distinct-per-pair weights, full-width broadcast as FC1)
    out_channels_fc2 = 10
    in_channels_fc2 = 16

    # Initialize FC2 weights and biases deterministically
    fc2_weights = torch.zeros(out_channels_fc2, in_channels_fc2)
    limit_fc2 = math.sqrt(6.0 / in_channels_fc2)
    for out_c in range(out_channels_fc2):
        for in_c in range(in_channels_fc2):
            fc2_weights[out_c, in_c] = math.sin(counter) * limit_fc2
            counter += 1
    fc2_biases = torch.zeros(out_channels_fc2)
    fc2_weights.requires_grad_(True)
    fc2_biases.requires_grad_(True)

    # Forward pass through FC2 (full width)
    fc2_output = torch.zeros(out_channels_fc2, fc_vector_size)
    for out_c in range(out_channels_fc2):
        for in_c in range(in_channels_fc2):
            fc2_output[out_c] += relu2_output[in_c] * fc2_weights[out_c, in_c]
        fc2_output[out_c] += fc2_biases[out_c]
    fc2_output.retain_grad()  # FC2 output — for backward_pass_cross_entropy_and_softmax comparison

    print(f'FC2 outputs (first channel/class, first 16 elements):\n {fc2_output[0, :16].tolist()}')
    print(f'FC2 outputs (second channel/class, first 16 elements):\n {fc2_output[1, :16].tolist()}')
    print(f'\n')

    # read_forward_inferenced_label_multiple_outputs and cross_entropy_loss on
    # the C++ side only ever read the first desired_batch slots of each
    # channel — i.e. desired_batch pixels of image 0, not one value per real
    # image (no global-average-pool is applied). Mirror that here rather than
    # pretending these are per-image scores.
    fc2_first_batch = fc2_output[:, :desired_batch]

    # Print Predicted "Labels" using argmax (really per-pixel-of-image-0, not per-image)
    scores = fc2_first_batch.T
    predicted_labels = torch.argmax(scores, dim=1)
    print(f"Predicted Labels (first {desired_batch} slots of channel data, not real per-image labels): {predicted_labels.tolist()}")
    print(f"Actual Labels: {labels.tolist()}")

    # Compute accuracy
    accuracy = (predicted_labels == labels).float().mean() * 100
    print(f"Accuracy: {accuracy.item():.2f}%")
    print(f'\n')

    # 2. Loss Calculation
    loss = cross_entropy_loss(fc2_first_batch, labels, desired_batch, out_channels_fc2)
    print(f"Cross-Entropy Loss (standard): {loss.item():.4f}")

    # ===================== BACKWARD PASS =====================
    # loss.backward() computes every gradient below via autograd — this is
    # the mathematically exact backward pass for the forward graph just
    # built above, so it's a correctness reference for the C++ backward
    # controller (TrainBackwardPassController), not a re-derivation of
    # its FHE-approximated formulas. Printed in reverse layer order to match
    # that controller's structure: Loss -> FC2 -> ReLU2 -> BN2 -> FC1 ->
    # AvgPool1 -> ReLU1 -> BN1 -> Conv1 -> AvgPool0 -> ReLU0 -> Conv0.
    print(f'\n')
    print("=================== BACKWARD PASS ===================")
    loss.backward()

    print("Backward 1.2 - Cross-Entropy/Softmax gradient (grad w.r.t. FC2 output)")
    print(f'  channel 0, first 16 elements: {fc2_output.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 2.1 - FC2: weight/bias gradients")
    print(f'  dW first row (class 0, all 16 in-channels): {fc2_weights.grad[0].tolist()}')
    print(f'  db (all 10 classes): {fc2_biases.grad.tolist()}')
    print("Backward 2.1 - FC2: gradient w.r.t. input (ReLU2 output)")
    print(f'  channel 0, first 16 elements: {relu2_output.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 3.1 - ReLU2: gradient w.r.t. input (BN2 output)")
    print(f'  channel 0, first 16 elements: {bn2_output.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 3.1.5 - BN2: learnable gamma2/beta2 gradients")
    print(f'  dGamma2: {gamma2.grad.tolist()}')
    print(f'  dBeta2: {beta2.grad.tolist()}')
    print("Backward 3.1.5 - BN2: gradient w.r.t. input (FC1 output)")
    print(f'  channel 0, first 16 elements: {fc1_output.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 3.2 - FC1: weight/bias gradients")
    print(f'  dW first row (out_c 0, all 16 in-channels): {fc1_weights.grad[0].tolist()}')
    print(f'  db (all 16 out-channels): {fc1_biases.grad.tolist()}')
    print("Backward 3.2 - FC1: gradient w.r.t. input (AvgPool1 output)")
    print(f'  channel 0, first 16 elements: {pool1_output_cpp.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 4.1 - AvgPool1: gradient w.r.t. input (ReLU1 output)")
    print(f'  channel 0, first 16 elements: {relu1_output.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 5.1 - ReLU1: gradient w.r.t. input (BN1 output)")
    print(f'  channel 0, first 16 elements: {bn1_output.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 5.2 - BN1: learnable gamma1/beta1 gradients")
    print(f'  dGamma1: {gamma1.grad.tolist()}')
    print(f'  dBeta1: {beta1.grad.tolist()}')
    print("Backward 5.2 - BN1: gradient w.r.t. input (Conv1 output)")
    print(f'  channel 0, first 16 elements: {fhe_sim_output1.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 6.1 - Conv1: weight/bias gradients")
    print(f'  dWeight1 (out_c 0, in_c 0, 3x3): {weight1.grad[0, 0].tolist()}')
    print(f'  dBias1: {bias1.grad.tolist()}')
    print("Backward 6.1 - Conv1: gradient w.r.t. input (AvgPool0 output)")
    print(f'  channel 0, first 16 elements: {pool_output_cpp.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 7.1 - AvgPool0: gradient w.r.t. input (ReLU0 output)")
    print(f'  channel 0, first 16 elements: {relu_output.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 8.1 - ReLU0: gradient w.r.t. input (Conv0 output)")
    print(f'  channel 0, first 16 elements: {fhe_sim_output.grad[0, :16].tolist()}')
    print(f'\n')

    print("Backward 9.1 - Conv0: weight/bias gradients")
    print(f'  dWeight (out_c 0, in_c 0, 3x3): {weight.grad[0, 0].tolist()}')
    print(f'  dBias: {bias.grad.tolist()}')
    print(f'\n')

    # ===================== OPTIMIZER STEP =====================
    # Plain SGD, matching optimizer_update's `param -= learningRate * grad`.
    learning_rate = 0.01
    print(f"Applying SGD update (learning_rate={learning_rate})...")
    params_before = {
        'weight[0,0,0,0]': weight[0, 0, 0, 0].item(),
        'weight1[0,0,0,0]': weight1[0, 0, 0, 0].item(),
        'gamma1[0]': gamma1[0].item(),
        'beta1[0]': beta1[0].item(),
        'fc1_weights[0,0]': fc1_weights[0, 0].item(),
        'gamma2[0]': gamma2[0].item(),
        'beta2[0]': beta2[0].item(),
        'fc2_weights[0,0]': fc2_weights[0, 0].item(),
    }
    with torch.no_grad():
        for param in [weight, bias, weight1, bias1, gamma1, beta1,
                      fc1_weights, fc1_biases, gamma2, beta2,
                      fc2_weights, fc2_biases]:
            if param.grad is not None:
                param -= learning_rate * param.grad
    print(f"  weight[0,0,0,0]:      {params_before['weight[0,0,0,0]']:.6f} -> {weight[0,0,0,0].item():.6f}")
    print(f"  weight1[0,0,0,0]:     {params_before['weight1[0,0,0,0]']:.6f} -> {weight1[0,0,0,0].item():.6f}")
    print(f"  gamma1[0]:            {params_before['gamma1[0]']:.6f} -> {gamma1[0].item():.6f}")
    print(f"  beta1[0]:             {params_before['beta1[0]']:.6f} -> {beta1[0].item():.6f}")
    print(f"  fc1_weights[0,0]:     {params_before['fc1_weights[0,0]']:.6f} -> {fc1_weights[0,0].item():.6f}")
    print(f"  gamma2[0]:            {params_before['gamma2[0]']:.6f} -> {gamma2[0].item():.6f}")
    print(f"  beta2[0]:             {params_before['beta2[0]']:.6f} -> {beta2[0].item():.6f}")
    print(f"  fc2_weights[0,0]:     {params_before['fc2_weights[0,0]']:.6f} -> {fc2_weights[0,0].item():.6f}")


if __name__ == "__main__":
    main()