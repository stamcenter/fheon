from datetime import date
import os
import sys
import argparse
import random

# Ensure top-level python directory is in sys.path so relative module imports work
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
import torch.nn as nn

from resnet20Model import ResNet20
from utils.cifar10 import train_loader, test_loader, train_dataset, test_dataset
from utils.train import train_model_function, inference_model_function, predict_single_image_function


def build_resnet20(channel_values=None, num_classes=10):
    if channel_values is None:
        channel_values = [16, 32, 64]
    return ResNet20(channel_values, num_classes=num_classes)


def get_device(selected_device=None):
    if selected_device is not None:
        return torch.device(selected_device)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train(checkpoint_path, epochs, lr, device):
    model = build_resnet20()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

    print(f"[TRAIN] Device: {device}, epochs: {epochs}, lr: {lr}")
    train_model_function(model, train_loader, criterion, optimizer, num_epochs=epochs, device=device)

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"[TRAIN] Model checkpoint saved in: {checkpoint_path}")

    _, accuracy = inference_model_function(model, test_loader, device=device)
    print(f"[TRAIN] Test accuracy after training: {accuracy:.2f}%")
    return model


def evaluate(checkpoint_path, device):
    model = build_resnet20()
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    _, accuracy = inference_model_function(model, test_loader, device=device)

    print(f"[EVAL] Checkpoint: {checkpoint_path}")
    print(f"[EVAL] Test accuracy: {accuracy:.2f}%")
    return accuracy


def predict(checkpoint_path, index, device, show_image=False):
    model = build_resnet20()
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    if index is None:
        index = random.randrange(len(test_dataset))

    image, label = test_dataset[index]
    predicted = predict_single_image_function(model, image.to(device), device=device)

    print(f"[PREDICT] Index: {index}")
    print(f"[PREDICT] Ground truth label: {label}")
    print(f"[PREDICT] Predicted label: {predicted}")

    if show_image:
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            # undo normalization
            mean = np.array([0.4914, 0.4822, 0.4465])
            std = np.array([0.2023, 0.1994, 0.2010])
            im = image.cpu().numpy().transpose((1, 2, 0))
            im = std * im + mean
            im = np.clip(im, 0, 1)
            plt.imshow(im)
            plt.title(f"label={label}, pred={predicted}")
            plt.axis('off')
            plt.show()
        except Exception as e:
            print(f"[PREDICT] Could not display image: {e}")

    return predicted


def parse_args():
    parser = argparse.ArgumentParser(description='ResNet20 training and inference on CIFAR-10')
    parser.add_argument('--mode', default='train', choices=['train', 'evaluate', 'predict'], help='Operation mode')
    parser.add_argument('--checkpoint', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', f'resnet20_cifar10_{date.today()}.pth'), help='Checkpoint path')
    parser.add_argument('--epochs', type=int, default=350, help='Number of epochs for training')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate for training')
    parser.add_argument('--device', default=None, help='Device for compute (e.g., cuda:0 or cpu)')
    parser.add_argument('--predict_index', type=int, default=None, help='Index to predict from test dataset')
    parser.add_argument('--show_image', action='store_true', help='Show predicted image when using predict mode')
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)

    if args.mode == 'train':
        train(args.checkpoint, args.epochs, args.lr, device)
    elif args.mode == 'evaluate':
        evaluate(args.checkpoint, device)
    elif args.mode == 'predict':
        predict(args.checkpoint, args.predict_index, device, args.show_image)


if __name__ == '__main__':
    main()
