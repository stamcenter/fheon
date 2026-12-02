"""
Exports every learnable parameter from a trained python/resnet20Model.py
ResNet20 checkpoint into plain CSV files under weights/tuneresnet20/, using the
naming convention examples/training/ImportPretrainedResNet20Weights.cpp and
examples/training/ResNet20FineTune.cpp already expect (matching the pattern already
used for weights/resnet20_tuning/'s older, folded-BN checkpoint):

  - conv weights: "{layerName}_weight.csv" (flat, row-major [outCh][inCh][row][col]
    for 3x3 convs, [outCh][inCh] for the two 1x1 shortcut convs -- both orders
    fall out of a plain torch tensor .flatten() with no reordering, since
    PyTorch tensors are C-contiguous / row-major by default and this codebase's
    kernel-tap index k=row*3+col matches that layout exactly, see
    ImportPretrainedResNet20Weights.cpp's own doc comment for how that mapping
    was verified against HEController::encode_kernel_optimized).
  - conv biases: "{layerName}_bias.csv" -- every Conv2d in resnet20Model.py is
    bias=False, so these are all zero. Our HE forward/backward still carries a
    bias slot per conv layer; importing zero keeps a fresh-imported model
    numerically identical to the PyTorch checkpoint's own (bias-free) forward
    pass, at the cost of that bias slot being technically trainable going
    forward (a bias=False conv has no PyTorch-side bias to freeze it against;
    left as a known, minor simplification rather than special-casing frozen
    parameters into the backward pass).
  - BN gamma/beta: "{layerName}_gamma.csv" / "{layerName}_beta.csv", from the
    checkpoint's real trained bn.weight/bn.bias (NOT identity-init placeholders
    like weights/resnet20_tuning/'s BN files, since this checkpoint -- unlike
    the old folded-BN inference export -- has real separate BN parameters).
    running_mean/running_var are NOT exported: our HE BatchNorm recomputes
    mean/var live from each batch (see he_forward_batch_norm), it never uses
    running statistics the way PyTorch's eval-mode BN does.
  - FC weight/bias: "layer_fc_weight.csv" / "layer_fc_bias.csv", real values
    (nn.Linear defaults to bias=True, and this model does have an fc.bias).

Exports the WHOLE model (stem, all 9 BasicBlocks including both shortcut
convs+BNs, FC) even though the current encrypted-import step only actually
imports stem+stage1 for now (see ImportPretrainedResNet20Weights.cpp's own
note on the one-ciphertext-per-weight-scalar scaling limit for stage2/3's
larger channel counts) -- so nothing needs re-exporting once that's resolved.

Run: python3 python/training/export_tuneresnet20_weights.py
     [--checkpoint path/to/checkpoint.pth] [--out-dir weights/tuneresnet20]
"""

import argparse
import os

import torch


def write_csv(path, values):
    with open(path, "w") as f:
        f.write(",".join(f"{v:.9g}" for v in values))


def export_conv(state_dict, torch_prefix, layer_name, out_dir):
    weight = state_dict[f"{torch_prefix}.weight"]
    out_channels = weight.shape[0]
    flat = weight.detach().cpu().reshape(-1).tolist()
    write_csv(os.path.join(out_dir, f"{layer_name}_weight.csv"), flat)
    # bias=False for every conv in resnet20Model.py -- see module doc comment.
    write_csv(os.path.join(out_dir, f"{layer_name}_bias.csv"), [0.0] * out_channels)
    print(f"  conv   {layer_name:32s} weight{tuple(weight.shape)} -> {len(flat)} values, bias(zero) x{out_channels}")


def export_bn(state_dict, torch_prefix, layer_name, out_dir):
    gamma = state_dict[f"{torch_prefix}.weight"].detach().cpu().reshape(-1).tolist()
    beta = state_dict[f"{torch_prefix}.bias"].detach().cpu().reshape(-1).tolist()
    write_csv(os.path.join(out_dir, f"{layer_name}_gamma.csv"), gamma)
    write_csv(os.path.join(out_dir, f"{layer_name}_beta.csv"), beta)
    # Running statistics: not used as the normalization statistics (the HE batch norm computes them from each batch),
    # but the diagonal training controllers start Newton's 1/sqrt(var + eps) of every channel from
    # 1/sqrt(running_var + eps), close to the batch value; a constant start does not converge over the 6 decades the
    # batch variances span.
    if f"{torch_prefix}.running_var" in state_dict:
        write_csv(os.path.join(out_dir, f"{layer_name}_running_mean.csv"), state_dict[f"{torch_prefix}.running_mean"].detach().cpu().reshape(-1).tolist())
        write_csv(os.path.join(out_dir, f"{layer_name}_running_var.csv"), state_dict[f"{torch_prefix}.running_var"].detach().cpu().reshape(-1).tolist())
    print(f"  bn     {layer_name:32s} {len(gamma)} channels (real trained gamma/beta)")


def export_fc(state_dict, torch_prefix, layer_name, out_dir):
    weight = state_dict[f"{torch_prefix}.weight"]
    bias = state_dict[f"{torch_prefix}.bias"]
    write_csv(os.path.join(out_dir, f"{layer_name}_weight.csv"), weight.detach().cpu().reshape(-1).tolist())
    write_csv(os.path.join(out_dir, f"{layer_name}_bias.csv"), bias.detach().cpu().reshape(-1).tolist())
    print(f"  fc     {layer_name:32s} weight{tuple(weight.shape)}, bias{tuple(bias.shape)}")


def main():
    parser = argparse.ArgumentParser(description="Export a resnet20Model.py checkpoint to weights/tuneresnet20/ CSVs")
    parser.add_argument("--checkpoint", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'resnet20_cifar10_2026-07-30.pth'))
    parser.add_argument("--out-dir", default="weights/tuneresnet20")
    args = parser.parse_args()

    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Exporting {args.checkpoint} -> {args.out_dir}/")

    export_conv(state_dict, "conv1", "layer0_conv1", args.out_dir)
    export_bn(state_dict, "bn1", "layer0_bn1", args.out_dir)

    blocks = [
        ("layer1_block1", False), ("layer1_block2", False), ("layer1_block3", False),
        ("layer2_block1", True), ("layer2_block2", False), ("layer2_block3", False),
        ("layer3_block1", True), ("layer3_block2", False), ("layer3_block3", False),
    ]
    for name, has_shortcut in blocks:
        export_conv(state_dict, f"{name}.conv1", f"{name}_conv1", args.out_dir)
        export_bn(state_dict, f"{name}.bn1", f"{name}_bn1", args.out_dir)
        export_conv(state_dict, f"{name}.conv2", f"{name}_conv2", args.out_dir)
        export_bn(state_dict, f"{name}.bn2", f"{name}_bn2", args.out_dir)
        if has_shortcut:
            export_conv(state_dict, f"{name}.shortcut_conv", f"{name}_shortcut", args.out_dir)
            export_bn(state_dict, f"{name}.shortcut_bn", f"{name}_bn_shortcut", args.out_dir)

    export_fc(state_dict, "fc", "layer_fc", args.out_dir)

    num_files = len([f for f in os.listdir(args.out_dir) if f.endswith(".csv")])
    print(f"\nDone: {num_files} CSV files written to {args.out_dir}/")


if __name__ == "__main__":
    main()
