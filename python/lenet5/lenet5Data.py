
import torch
import csv
import os
import numpy as np

# Use absolute path for weights file
script_dir = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.abspath(os.path.join(script_dir, '../models/lenet5_bn_2026-02-09.pth'))
data_path = os.path.abspath(os.path.join(script_dir, '../../weights/lenet5/')) + '/'
os.makedirs(data_path, exist_ok=True)
print(f"Loading weights from: {WEIGHTS_DIR}")
weights = torch.load(WEIGHTS_DIR, weights_only=True)
layers = ['Conv1', 'Conv2', 'FC1', 'FC2', 'FC3']

def export_weights_no_bn(weights, data_path, layers):
    """Export weights for model without batch norm."""
    i = 0
    for layer in weights.keys():
        data = weights[layer].numpy() if hasattr(weights[layer], 'numpy') else weights[layer]
        if 'bias' in layer:
            filename = f'{data_path}{layers[i]}_bias.csv'
            with open(filename, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerows(data.flatten().reshape(1, -1))
            i += 1
        else:
            filename = f'{data_path}{layers[i]}_weight.csv'
            with open(filename, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerows(data.flatten().reshape(1, -1))
    print("All Layers Exported (no batch norm)")

def fold_batch_norm(w, b, bn_w, bn_b, bn_rm, bn_rv, bn_eps, is_conv=True):
    """Fold batch norm into conv or linear weights and bias."""
    if b is None:
        b = np.zeros(w.shape[0], dtype=w.dtype)
    std = np.sqrt(bn_rv + bn_eps)
    if is_conv:
        w_folded = w * (bn_w / std)[:, None, None, None]
    else:
        w_folded = w * (bn_w / std)[:, None]
    b_folded = (b - bn_rm) / std * bn_w + bn_b
    return w_folded, b_folded

def export_weights_with_bn(weights, data_path, layers):
    """Export weights for model with batch norm (folded)."""
    # Fold conv1 + bn1
    conv1_w = weights['conv1.weight'].cpu().numpy()
    conv1_b = weights.get('conv1.bias', None)
    if conv1_b is not None:
        conv1_b = conv1_b.cpu().numpy()
    bn1_w = weights['bn1.weight'].cpu().numpy()
    bn1_b = weights['bn1.bias'].cpu().numpy()
    bn1_rm = weights['bn1.running_mean'].cpu().numpy()
    bn1_rv = weights['bn1.running_var'].cpu().numpy()
    bn1_eps = 1e-5
    conv1_w_folded, conv1_b_folded = fold_batch_norm(conv1_w, conv1_b, bn1_w, bn1_b, bn1_rm, bn1_rv, bn1_eps, is_conv=True)

    # Fold conv2 + bn2
    conv2_w = weights['conv2.weight'].cpu().numpy()
    conv2_b = weights.get('conv2.bias', None)
    if conv2_b is not None:
        conv2_b = conv2_b.cpu().numpy()
    bn2_w = weights['bn2.weight'].cpu().numpy()
    bn2_b = weights['bn2.bias'].cpu().numpy()
    bn2_rm = weights['bn2.running_mean'].cpu().numpy()
    bn2_rv = weights['bn2.running_var'].cpu().numpy()
    bn2_eps = 1e-5
    conv2_w_folded, conv2_b_folded = fold_batch_norm(conv2_w, conv2_b, bn2_w, bn2_b, bn2_rm, bn2_rv, bn2_eps, is_conv=True)

    # Export folded conv1
    with open(f'{data_path}Conv1_weight.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(conv1_w_folded.reshape(conv1_w_folded.shape[0], -1))
    with open(f'{data_path}Conv1_bias.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(conv1_b_folded.reshape(1, -1))

    # Export folded conv2
    with open(f'{data_path}Conv2_weight.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(conv2_w_folded.reshape(conv2_w_folded.shape[0], -1))
    with open(f'{data_path}Conv2_bias.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(conv2_b_folded.reshape(1, -1))

    # Fold and export FC layers with batch norm (fc1+bn3, fc2+bn4), fc3 has no batch norm
    # FC1 + BN3
    fc1_w = weights['fc1.weight'].cpu().numpy()
    fc1_b = weights['fc1.bias'].cpu().numpy()
    bn3_w = weights['bn3.weight'].cpu().numpy()
    bn3_b = weights['bn3.bias'].cpu().numpy()
    bn3_rm = weights['bn3.running_mean'].cpu().numpy()
    bn3_rv = weights['bn3.running_var'].cpu().numpy()
    bn3_eps = 1e-5
    fc1_w_folded, fc1_b_folded = fold_batch_norm(fc1_w, fc1_b, bn3_w, bn3_b, bn3_rm, bn3_rv, bn3_eps, is_conv=False)
    with open(f'{data_path}FC1_weight.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(fc1_w_folded.reshape(fc1_w_folded.shape[0], -1))
    with open(f'{data_path}FC1_bias.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(fc1_b_folded.reshape(1, -1))

    # FC2 + BN4
    fc2_w = weights['fc2.weight'].cpu().numpy()
    fc2_b = weights['fc2.bias'].cpu().numpy()
    bn4_w = weights['bn4.weight'].cpu().numpy()
    bn4_b = weights['bn4.bias'].cpu().numpy()
    bn4_rm = weights['bn4.running_mean'].cpu().numpy()
    bn4_rv = weights['bn4.running_var'].cpu().numpy()
    bn4_eps = 1e-5
    fc2_w_folded, fc2_b_folded = fold_batch_norm(fc2_w, fc2_b, bn4_w, bn4_b, bn4_rm, bn4_rv, bn4_eps, is_conv=False)
    with open(f'{data_path}FC2_weight.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(fc2_w_folded.reshape(fc2_w_folded.shape[0], -1))
    with open(f'{data_path}FC2_bias.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(fc2_b_folded.reshape(1, -1))

    # FC3 (no batch norm)
    fc3_w = weights['fc3.weight'].cpu().numpy()
    fc3_b = weights['fc3.bias'].cpu().numpy()
    with open(f'{data_path}FC3_weight.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(fc3_w.reshape(fc3_w.shape[0], -1))
    with open(f'{data_path}FC3_bias.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(fc3_b.reshape(1, -1))
    print("All Layers Exported (batch norm folded)")

# Choose which function to use:
# export_weights_no_bn(weights, data_path, layers)
export_weights_with_bn(weights, data_path, layers)