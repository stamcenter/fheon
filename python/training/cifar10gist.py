from datetime import date
import os
import sys
import argparse

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TRAINING_DIR = os.path.abspath(os.path.dirname(__file__))
for path in (ROOT_DIR, TRAINING_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

from resnet20Model import ResNet20
from utils.cifar10 import training_transform, validation_transform
from utils.train import train_model_function, inference_model_function
import gist


def make_cifar10_test_loader(root, batch_size=100):
    test_dataset = torchvision.datasets.CIFAR10(
        root=root,
        train=False,
        download=True,
        transform=validation_transform,
    )
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


def build_resnet20(channel_values=None, num_classes=10):
    if channel_values is None:
        channel_values = [64, 128, 256]
    return ResNet20(channel_values, num_classes=num_classes)


def get_device(selected_device=None):
    if selected_device is not None:
        return torch.device(selected_device)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train_resnet20_with_gist(checkpoint_path, subset_size, k, lambd, batch_size, epochs, lr, seed, device):
    root = gist.load_cifar10_root()
    train_dataset, subset_indices = gist.load_cifar10_subset(root, subset_size=subset_size, seed=seed)
    X, y = gist.flatten_cifar_images(train_dataset, subset_indices)

    print(f"[GIST] Selected subset size: {subset_size}")
    print(f"[GIST] Feature shape: {X.shape}")
    print(f"[GIST] Label distribution on subset: {torch.tensor(y).bincount().tolist()}")

    result = gist.gist_select(X, y, k=k, lambd=lambd)
    selected_local = np.array(result['selected'], dtype=np.int64)
    selected_global = np.array(subset_indices, dtype=np.int64)[selected_local]

    print("\n[GIST] Selection summary:")
    print(f"  threshold: {result['threshold']:.4f}")
    print(f"  selected count: {len(selected_global)} / {subset_size}")
    print(f"  objective: {result['objective']:.4f}")
    print(f"  utility: {result['utility']:.4f}")
    print(f"  diversity: {result['diversity']:.4f}")
    print(f"  selected class counts: {gist.summarize_selection(selected_local, y)}")

    selected_loader, selected_subset = gist.make_dataloader_from_indices(root, selected_global.tolist(), training_transform, batch_size=batch_size)
    print(f"\n[DATA] Created DataLoader for selected samples: {len(selected_subset)} examples")

    model = build_resnet20()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

    print(f"[TRAIN] Starting training on selected set with {len(selected_subset)} samples")
    train_model_function(model, selected_loader, criterion, optimizer, num_epochs=epochs, device=device)

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"[TRAIN] Checkpoint saved to: {checkpoint_path}")

    _, accuracy = inference_model_function(model, make_cifar10_test_loader(root, batch_size=batch_size), device=device)
    print(f"[EVAL] Test accuracy on CIFAR-10 test set: {accuracy:.2f}%")
    return model


def parse_args():
    parser = argparse.ArgumentParser(description='ResNet20 training with GIST-selected CIFAR-10 subset')
    parser.add_argument('--checkpoint', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', f'resnet20_gist_{date.today()}.pth'), help='Checkpoint path')
    parser.add_argument('--subset_size', type=int, default=10000, help='Size of the CIFAR-10 subset to select from')
    parser.add_argument('--k', type=int, default=-1, help='Number of examples to select with GIST; use full subset if <=0')
    parser.add_argument('--lambda_div', type=float, default=0.25, help='Diversity tradeoff parameter')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for subset selection')
    parser.add_argument('--device', default=None, help='Device to use, e.g. cuda:0 or cpu')
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")

    selected_k = args.subset_size if args.k <= 0 else args.k
    train_resnet20_with_gist(
        checkpoint_path=args.checkpoint,
        subset_size=args.subset_size,
        k=selected_k,
        lambd=args.lambda_div,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        device=device,
    )


if __name__ == '__main__':
    main()
