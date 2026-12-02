"""Fixed ReLU bounds of the FHEON CIFAR models (examples/ReluScales.h), in plaintext from their CSV weights.

The bound of a ReLU is the largest |pre-activation| over the dataset, +5%, rounded up (ResNet: to an integer, VGG: to
0.1). The networks are those of the FHEON examples (average pooling, 1x1 stride-2 shortcuts, global average pooling;
tuneresnet20 is the fine-tuned ResNet-20 of ResNet20FineTune, with batch norm on the statistics of each batch of 16) and
the images are normalized as include/fheon/utils/UtilsImage.h does (CIFAR-10 mean / std, also for CIFAR-100). The script
also prints the plaintext accuracy, which checks the weights and the architecture.

Usage: python3 compute_relu_scales.py <resnet20|resnet34|vgg11|vgg16|tuneresnet20> [splits, default train,test] [repo root]
"""
import os, pickle, re, sys
import numpy as np
import torch
import torch.nn.functional as F

model = sys.argv[1]
splits = (sys.argv[2] if len(sys.argv) > 2 else 'train,test').split(',')
root = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
W = os.path.join(root, 'weights', model)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM = re.compile(r'-?\d+\.?\d*(?:[eE][-+]?\d+)?')

def csv(name, shape):
    vals = np.array([float(x) for x in NUM.findall(open(os.path.join(W, name + '.csv')).read())], dtype=np.float64)
    assert vals.size == int(np.prod(shape)), (name, vals.size, shape)
    return torch.tensor(vals.reshape(shape), device=dev)

MEAN = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float64, device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.2023, 0.1994, 0.2010], dtype=torch.float64, device=dev).view(1, 3, 1, 1)

def cifar10(split):
    d = os.path.join(root, 'datasets', 'cifar-10-batches-py')
    files = [f'data_batch_{i}' for i in range(1, 6)] if split == 'train' else ['test_batch']
    xs, ys = [], []
    for f in files:
        b = pickle.load(open(os.path.join(d, f), 'rb'), encoding='bytes')
        xs.append(b[b'data']); ys += b[b'labels']
    return np.concatenate(xs).reshape(-1, 3, 32, 32), np.array(ys)

def cifar100(split):
    assert split == 'test', 'only the CIFAR-100 test set is in datasets/'
    raw = np.fromfile(os.path.join(root, 'datasets', 'cifar-100-binary', 'test.bin'), dtype=np.uint8).reshape(-1, 2 + 3072)
    return raw[:, 2:].reshape(-1, 3, 32, 32), raw[:, 1].astype(np.int64)

class Tracker:
    """max |x| of every ReLU input, in the order the network applies them"""
    def __init__(self): self.maxima = []; self.i = 0
    def relu(self, x):
        m = x.abs().amax().item()
        if self.i == len(self.maxima): self.maxima.append(m)
        else: self.maxima[self.i] = max(self.maxima[self.i], m)
        self.i += 1
        return F.relu(x)

def conv(x, name, cin, cout, stride=1, k=3, pad=1):
    return F.conv2d(x, csv(name + '_weight', (cout, cin, k, k)), csv(name + '_bias', (cout,)), stride=stride, padding=pad)

def conv_opt_bias(x, name, cin, cout, stride=1, k=3, pad=1):
    bias = csv(name + '_bias', (cout,)) if os.path.exists(os.path.join(W, name + '_bias.csv')) else None
    return F.conv2d(x, csv(name + '_weight', (cout, cin, k, k)), bias, stride=stride, padding=pad)

def bn(x, name, c, eps=1e-5):
    """batch norm with the statistics of the batch (training mode, as the fine-tuning runs it)"""
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    var = x.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
    gamma = csv(name + '_gamma', (c,)).view(1, c, 1, 1); beta = csv(name + '_beta', (c,)).view(1, c, 1, 1)
    return (x - mean) / torch.sqrt(var + eps) * gamma + beta

def tune_resnet(x, t, channels, blocks, classes):
    x = t.relu(bn(conv_opt_bias(x, 'layer0_conv1', 3, channels[0]), 'layer0_bn1', channels[0]))
    cin = channels[0]
    for s, (c, n) in enumerate(zip(channels, blocks)):
        for b in range(1, n + 1):
            name = f'layer{s+1}_block{b}'
            stride = 2 if (b == 1 and s > 0) else 1
            y = t.relu(bn(conv_opt_bias(x, name + '_conv1', cin, c, stride), name + '_bn1', c))
            y = bn(conv_opt_bias(y, name + '_conv2', c, c), name + '_bn2', c)
            short = bn(conv_opt_bias(x, name + '_shortcut', cin, c, 2, k=1, pad=0), name + '_bn_shortcut', c) if stride == 2 else x
            x = t.relu(y + short)
            cin = c
    x = x.mean(dim=(2, 3))
    return linear(x, 'layer_fc', channels[-1], classes)

def linear(x, name, fin, fout):
    return F.linear(x, csv(name + '_weight', (fout, fin)), csv(name + '_bias', (fout,)))

def resnet(x, t, channels, blocks, classes):
    x = t.relu(conv(x, 'layer0_conv1', 3, channels[0]))
    cin = channels[0]
    for s, (c, n) in enumerate(zip(channels, blocks)):
        for b in range(1, n + 1):
            name = f'layer{s+1}_block{b}'
            stride = 2 if (b == 1 and s > 0) else 1
            y = t.relu(conv(x, name + '_conv1', cin, c, stride))
            y = conv(y, name + '_conv2', c, c)
            short = conv(x, name + '_shortcut', cin, c, 2, k=1, pad=0) if stride == 2 else x
            x = t.relu(y + short)
            cin = c
    x = x.mean(dim=(2, 3))
    return linear(x, 'layer_fc', channels[-1], classes)

def vgg(x, t, plan, channels):
    """plan: per convolution, whether a 2x2 average pooling follows ('P') or the global pooling ('G')"""
    cin = 3
    for i, (c, after) in enumerate(plan):
        x = t.relu(conv(x, f'conv{i+1}', cin, c))
        cin = c
        if after == 'P': x = F.avg_pool2d(x, 2)
        if after == 'G': x = x.mean(dim=(2, 3))
    x = t.relu(linear(x, 'fc1', cin, 1024))
    x = t.relu(linear(x, 'fc2', 1024, 1024))
    return linear(x, 'fc3', 1024, 10)

C = [16, 32, 64, 128]
MODELS = {
    'resnet20': (cifar10, lambda x, t: resnet(x, t, C[:3], [3, 3, 3], 10)),
    'tuneresnet20': (cifar10, lambda x, t: tune_resnet(x, t, C[:3], [3, 3, 3], 10)),
    'resnet34': (cifar100, lambda x, t: resnet(x, t, C, [3, 4, 6, 3], 100)),
    'vgg11': (cifar10, lambda x, t: vgg(x, t, [(16, 'P'), (32, 'P'), (64, ''), (64, 'P'), (128, ''), (128, 'P'), (128, ''), (128, 'G')], C)),
    'vgg16': (cifar10, lambda x, t: vgg(x, t, [(16, ''), (16, 'P'), (32, ''), (32, 'P'), (64, ''), (64, ''), (64, 'P'), (128, ''), (128, ''),
                                               (128, 'P'), (128, ''), (128, ''), (128, 'G')], C)),
}
load, net = MODELS[model]
t = Tracker()
with torch.no_grad():
    for split in splits:
        imgs, labels = load(split)
        correct = 0
        step = 16 if model == 'tuneresnet20' else 1000
        for i in range(0, len(imgs), step):
            x = (torch.tensor(imgs[i:i+step], dtype=torch.float64, device=dev) / 255.0 - MEAN) / STD
            t.i = 0
            out = net(x, t)
            correct += (out.argmax(1).cpu().numpy() == labels[i:i+step]).sum()
        print(f'{model} {split}: accuracy {correct / len(imgs):.4f} ({len(imgs)} images)')
print('max |pre-activation|:', ' '.join(f'{m:.3f}' for m in t.maxima))
print('+5%, rounded up:     ', ' '.join(str(int(np.ceil(m * 1.05))) for m in t.maxima))
print('+5%, up to 0.1:      ', ' '.join(f'{np.ceil(m * 1.05 * 10) / 10:.1f}' for m in t.maxima))
