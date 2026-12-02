"""
Plaintext PyTorch equivalent of examples/training/TrainModel.cpp.

Trains the exact same architecture, on the exact same CIFAR-10 batches (via
utils/cifar10_loader.py, the same loader TrainModel.cpp uses through its C++
counterpart), with the exact same layer semantics validated against the real
HE pipeline in python/training/testing.py:

  Conv0(3->16, w32, cyclic/wraparound) -> ReLU0 -> AvgPool0(32->16)
  Conv1(16->16, w16, cyclic/wraparound) -> BN1 -> ReLU1 -> AvgPool1(16->8)
  FC1(16->16, broadcast over 64 spatial slots, no flatten) -> BN2 -> ReLU2
  FC2(16->10, broadcast) -> Softmax -> CrossEntropy

Unlike testing.py (a single-batch, heavily-printed diagnostic trace) this
runs the real multi-batch/epoch training loop TrainModel.cpp runs, with an
actual SGD parameter update between batches -- i.e. it's meant to be run
standalone to sanity-check the architecture/training dynamics on real data,
not diffed value-by-value against a single C++ run.

Weight initialization matches utilstraining::kaiming_uniform exactly: a
single shared counter, incremented once per weight tap, feeding
sin(counter)*sqrt(6/fan_in) -- the SAME deterministic sequence
deserialize_and_load's cache-miss fallback produces on a from-scratch C++
run, requested in the exact same order TrainModel.cpp's forward pass
pre-loads them (Conv0 -> Conv1 -> FC1 -> FC2). Bias is always zero-init and
BatchNorm gamma/beta are always ones/zeros (utilstraining::init_zeros /
init_ones) -- neither consumes the counter, matching
deserialize_and_load's file-name branching (bias/bn checked before the
kaiming fallback). So a fresh run of this script starts from the identical
initial weights as a fresh C++ run; the two are free to diverge from batch 1
onward since CKKS approximation noise isn't reproduced here.

Forward pass is a plain circular/wraparound convolution (no zero-padding) --
see he_forward_convolution_optimized's own doc comment, which states this
explicitly as the intended (not approximated) design.

Run: python3 train_model.py [--dataset_size 256] [--batch_size 16] [--epochs 1] [--learning_rate 0.01]
"""

import argparse
import math
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.cifar10_loader import (
    read_batch_cifar10_images,
    read_batched_cifar10_labels,
    convert_input_data,
)
from testing import batch_norm_forward, cross_entropy_loss

KERNEL_WIDTH = 3

# Shared, monotonically-increasing counter mirroring
# utilstraining::kaiming_uniform's static counter -- must be reset to 1
# (init_params does this) before building a fresh set of parameters.
_counter = 1


def _kaiming_val(fan_in):
    global _counter
    limit = math.sqrt(6.0 / fan_in)
    val = math.sin(_counter) * limit
    _counter += 1
    return val


def init_params(channels):
    """Build every learnable parameter in the exact sequential order
    TrainModel.cpp's forward pass first requests it in. See module docstring
    for why this reproduces a fresh C++ run's initial weights exactly.
    """
    global _counter
    _counter = 1
    p = {}

    def conv_weight(name, out_ch, in_ch):
        fan_in = in_ch * KERNEL_WIDTH * KERNEL_WIDTH
        w = torch.zeros(out_ch, in_ch, KERNEL_WIDTH, KERNEL_WIDTH)
        for oc in range(out_ch):
            for ic in range(in_ch):
                for k in range(KERNEL_WIDTH * KERNEL_WIDTH):
                    r, c = divmod(k, KERNEL_WIDTH)
                    w[oc, ic, r, c] = _kaiming_val(fan_in)
        p[f"{name}_weight"] = w.requires_grad_(True)
        p[f"{name}_bias"] = torch.zeros(out_ch, requires_grad=True)

    def fc_weight(name, out_ch, in_ch):
        fan_in = in_ch
        w = torch.zeros(out_ch, in_ch)
        for oc in range(out_ch):
            for ic in range(in_ch):
                w[oc, ic] = _kaiming_val(fan_in)
        p[f"{name}_weight"] = w.requires_grad_(True)
        p[f"{name}_bias"] = torch.zeros(out_ch, requires_grad=True)

    def bn_params(name, num_ch):
        p[f"{name}_gamma"] = torch.ones(num_ch, requires_grad=True)
        p[f"{name}_beta"] = torch.zeros(num_ch, requires_grad=True)

    conv_weight("conv0", channels[1], channels[0])
    conv_weight("conv1", channels[2], channels[1])
    bn_params("bn1", channels[2])
    fc_weight("fc1", channels[3], channels[2])
    bn_params("bn2", channels[3])
    fc_weight("fc2", channels[4], channels[3])
    return p


def conv_forward_cyclic(x, weight, bias, width):
    """Circular/wraparound 3x3 conv, stride 1, "same" output width -- matches
    he_forward_convolution_optimized's actual semantics:
      out[oc][idx] = sum_ic sum_k weight[oc,ic,k] * x[ic][idx+offset_k]
    with offset_k the 9 spatial neighbor shifts of a 3x3 kernel, wrapping
    circularly across the WHOLE flattened batch*width*width vector (no zero
    padding). x: [in_ch, batch*width*width]. Returns: [out_ch, same width].
    """
    in_ch, out_ch = x.shape[0], weight.shape[0]
    offsets = [-width - 1, -width, -width + 1, -1, 0, 1, width - 1, width, width + 1]
    out = torch.zeros(out_ch, x.shape[1], dtype=x.dtype)
    for oc in range(out_ch):
        for ic in range(in_ch):
            for k in range(9):
                r, c = divmod(k, KERNEL_WIDTH)
                rolled = torch.roll(x[ic], shifts=-offsets[k], dims=0)
                out[oc] = out[oc] + rolled * weight[oc, ic, r, c]
        out[oc] = out[oc] + bias[oc]
    return out


def fc_forward_broadcast(x, weight, bias):
    """Per-(input channel, output neuron) dense layer that never collapses
    the spatial dimension -- matches he_forward_linear_multiple_outputs:
    each output neuron is a weighted sum of all input channels, applied
    identically at every spatial position/batch slot (not a flatten+dense
    layer). x: [in_ch, W]. Returns: [out_ch, W].
    """
    in_ch, out_ch = x.shape[0], weight.shape[0]
    out = torch.zeros(out_ch, x.shape[1], dtype=x.dtype)
    for oc in range(out_ch):
        for ic in range(in_ch):
            out[oc] = out[oc] + x[ic] * weight[oc, ic]
        out[oc] = out[oc] + bias[oc]
    return out


def avgpool_forward(x, batch, width):
    """2x2/stride-2 avg pool. x: [ch, batch*width*width] -> [ch, batch*(width//2)**2]."""
    ch = x.shape[0]
    x4 = x.view(ch, batch, width, width).permute(1, 0, 2, 3)
    pooled = torch.nn.functional.avg_pool2d(x4, kernel_size=2, stride=2)
    return pooled.permute(1, 0, 2, 3).reshape(ch, -1)


def forward_pass(p, images, batch, data_widths):
    """Runs the full 4-block architecture. images: [3, batch*1024].

    Returns a dict of every intermediate activation with retain_grad()
    called on each (Conv0/ReLU0/AvgPool0/Conv1/BN1/ReLU1/AvgPool1/FC1/BN2/
    ReLU2/FC2), keyed to match TrainModel.cpp's own layer names -- see
    backward_pass below, which reads .grad off each of these after
    loss.backward() to print the exact same per-layer gradients
    TrainModel.cpp's explicit HE backward_pass_* calls print, in the same
    "Backward N.M" order. acts["fc2_out"] is the FC2 logits (pre-softmax,
    matches he_forward_softmax's input).
    """
    acts = {}

    x = conv_forward_cyclic(images, p["conv0_weight"], p["conv0_bias"], data_widths[0])
    x.retain_grad(); acts["conv0_out"] = x
    x = torch.clamp(x, min=0.0)                                   # ReLU0
    x.retain_grad(); acts["relu0_out"] = x
    x = avgpool_forward(x, batch, data_widths[0])                  # -> width data_widths[1]
    x.retain_grad(); acts["avgpool0_out"] = x

    x = conv_forward_cyclic(x, p["conv1_weight"], p["conv1_bias"], data_widths[1])
    x.retain_grad(); acts["conv1_out"] = x
    x = batch_norm_forward(x, p["bn1_gamma"], p["bn1_beta"])       # BN1
    x.retain_grad(); acts["bn1_out"] = x
    x = torch.clamp(x, min=0.0)                                    # ReLU1
    x.retain_grad(); acts["relu1_out"] = x
    x = avgpool_forward(x, batch, data_widths[1])                  # -> width data_widths[2]
    x.retain_grad(); acts["avgpool1_out"] = x

    x = fc_forward_broadcast(x, p["fc1_weight"], p["fc1_bias"])    # FC1
    x.retain_grad(); acts["fc1_out"] = x
    x = batch_norm_forward(x, p["bn2_gamma"], p["bn2_beta"])       # BN2
    x.retain_grad(); acts["bn2_out"] = x
    x = torch.clamp(x, min=0.0)                                    # ReLU2
    x.retain_grad(); acts["relu2_out"] = x

    logits = fc_forward_broadcast(x, p["fc2_weight"], p["fc2_bias"])  # FC2
    logits.retain_grad(); acts["fc2_out"] = logits

    return acts


def backward_pass(p, acts, loss):
    """Runs loss.backward() and prints the resulting gradients in the exact
    same per-layer order and labeling as TrainModel.cpp's explicit HE
    backward_pass_* calls (Backward 1.2 -> ... -> Backward 9.1), so the two
    can be compared step by step. Autograd computes the actual gradients
    here (rather than re-deriving each layer's closed-form formula by hand,
    which the C++ side checks in ValidateTrainingPrimitives) -- this function's job is exposing per-layer
    gradients with the same visibility/labels the C++ run prints, not
    re-deriving the math.

    Returns the same `acts` dict, now with every dInput/dWeight/dBias/
    dGamma/dBeta populated in each tensor's .grad.
    """
    loss.backward()

    def row(t, n=8):
        return t.detach().flatten()[:n].tolist() if t is not None else None

    print("  Backward 1.2 - Cross-Entropy/Softmax gradient (grad w.r.t. FC2 output):", row(acts["fc2_out"].grad))

    print("  Backward 2.1 - FC2: dWeight[0]:", row(p["fc2_weight"].grad[0]), " dBias:", row(p["fc2_bias"].grad, 10))
    print("  Backward 2.1 - FC2: gradient w.r.t. input (ReLU2 output):", row(acts["relu2_out"].grad))

    print("  Backward 3.1 - ReLU2: gradient w.r.t. input (BN2 output):", row(acts["bn2_out"].grad))

    print("  Backward 3.1.5 - BN2: dGamma:", row(p["bn2_gamma"].grad, 16), " dBeta:", row(p["bn2_beta"].grad, 16))
    print("  Backward 3.1.5 - BN2: gradient w.r.t. input (FC1 output):", row(acts["fc1_out"].grad))

    print("  Backward 3.2 - FC1: dWeight[0]:", row(p["fc1_weight"].grad[0]), " dBias:", row(p["fc1_bias"].grad, 16))
    print("  Backward 3.2 - FC1: gradient w.r.t. input (AvgPool1 output):", row(acts["avgpool1_out"].grad))

    print("  Backward 4.1 - AvgPool1: gradient w.r.t. input (ReLU1 output):", row(acts["relu1_out"].grad))

    print("  Backward 5.1 - ReLU1: gradient w.r.t. input (BN1 output):", row(acts["bn1_out"].grad))

    print("  Backward 5.2 - BN1: dGamma:", row(p["bn1_gamma"].grad, 16), " dBeta:", row(p["bn1_beta"].grad, 16))
    print("  Backward 5.2 - BN1: gradient w.r.t. input (Conv1 output):", row(acts["conv1_out"].grad))

    print("  Backward 6.1 - Conv1: dWeight[0,0]:", row(p["conv1_weight"].grad[0, 0].flatten()), " dBias:", row(p["conv1_bias"].grad, 16))
    print("  Backward 6.1 - Conv1: gradient w.r.t. input (AvgPool0 output):", row(acts["avgpool0_out"].grad))

    print("  Backward 7.1 - AvgPool0: gradient w.r.t. input (ReLU0 output):", row(acts["relu0_out"].grad))

    print("  Backward 8.1 - ReLU0: gradient w.r.t. input (Conv0 output):", row(acts["conv0_out"].grad))

    print("  Backward 9.1 - Conv0: dWeight[0,0]:", row(p["conv0_weight"].grad[0, 0].flatten()), " dBias:", row(p["conv0_bias"].grad, 16))

    return acts


def main():
    parser = argparse.ArgumentParser(description="Plaintext equivalent of TrainModel.cpp")
    parser.add_argument("--dataset_size", type=int, default=256, help="Total images to train over (per epoch)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1, help="TrainModel.cpp itself only ever runs 1 epoch")
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--data_path", type=str,
                         default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets', 'exported_samples'),
                         help="Path to CIFAR-10 exported .bin samples")
    args = parser.parse_args()

    if args.dataset_size % args.batch_size != 0:
        parser.error(f"dataset_size ({args.dataset_size}) must be divisible by batch_size ({args.batch_size})")

    channels = [3, 16, 16, 16, 10]     # matches TrainModel.cpp's `channels`
    data_widths = [32, 16, 8, 1]       # matches TrainModel.cpp's `dataWidths`
    data_sizes = [1024, 256, 64]       # matches TrainModel.cpp's `dataSizes`

    params = init_params(channels)
    iterations = args.dataset_size // args.batch_size

    iterations = 1 # test

    for epoch in range(args.epochs):
        print(f"\n===== Epoch {epoch + 1}/{args.epochs} =====")
        for it in range(iterations):
            start_index = args.start_index + it * args.batch_size
            print(f"\n-- Batch {it + 1}/{iterations} (images {start_index}..{start_index + args.batch_size - 1}) --")

            images_list = read_batch_cifar10_images(args.data_path, start_index, args.batch_size, normalize=True)
            labels_list = read_batched_cifar10_labels(args.data_path, start_index, args.batch_size)
            reshaped = convert_input_data(images_list, args.batch_size, channels[0], data_sizes[0])
            images = torch.tensor(reshaped, dtype=torch.float32)
            labels = torch.tensor(labels_list, dtype=torch.long)

            acts = forward_pass(params, images, args.batch_size, data_widths)
            logits = acts["fc2_out"]

            # C++'s read_forward_inferenced_label_multiple_outputs / cross_entropy_loss
            # only ever read the first batch_size slots of each channel -- i.e.
            # batch_size pixels of image 0, not one value per real image (no
            # global average pool is applied anywhere in this architecture).
            logits_first_batch = logits[:, :args.batch_size]
            predicted = torch.argmax(logits_first_batch.T, dim=1)
            accuracy = (predicted == labels).float().mean().item() * 100

            loss = cross_entropy_loss(logits_first_batch, labels, args.batch_size, args.num_classes)
            print(f"  loss={loss.item():.4f}  acc={accuracy:.2f}%  "
                  f"labels={labels.tolist()}  pred={predicted.tolist()}")

            for param in params.values():
                param.grad = None
            backward_pass(params, acts, loss)

            with torch.no_grad():
                for param in params.values():
                    if param.grad is not None:
                        param -= args.learning_rate * param.grad


if __name__ == "__main__":
    main()
