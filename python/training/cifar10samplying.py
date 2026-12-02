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
from torch.utils.data import DataLoader, random_split

from resnet20Model import ResNet20
from utils.cifar10 import training_transform, validation_transform
from utils.train import train_model_function, inference_model_function
from utils.cifar10_export import export_cifar10_images_as_bin
from gist_sampling import gist_sample

def stratified_sample_cifar10(args):
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("Sampling CIFAR-10 dataset...")

    # group the images in the training set by class
    train_dataset = torchvision.datasets.CIFAR10(root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'), train=True, download=True, transform=training_transform)
    class_to_indices = {i: [] for i in range(10)}
    for idx, (_, label) in enumerate(train_dataset):
        class_to_indices[label].append(idx)
    
    #print the number of images in each class
    for class_label, indices in class_to_indices.items():
        print(f"Class {class_label}: {len(indices)} images")
    
    # sample 1000 random images from each class
    sampled_indices = []
    for class_label, indices in class_to_indices.items():
        sampled_indices.extend(np.random.choice(indices, size=args.sample_size // 10, replace=False))

    #print the number of images in the sampled dataset
    print(f"Sampled dataset size: {len(sampled_indices)} images")

    # Shuffle sampled indices so the subset is randomized
    sampled_indices = np.asarray(sampled_indices, dtype=int)
    sampled_indices = sampled_indices[np.random.permutation(len(sampled_indices))].tolist()
    print(f"Shuffled sampled dataset size: {len(sampled_indices)} images")

    return sampled_indices

def random_sample_cifar10(args):
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("Randomly sampling CIFAR-10 dataset...")

    # Load the CIFAR-10 training dataset
    train_dataset = torchvision.datasets.CIFAR10(root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'), train=True, download=True, transform=training_transform)

    # Randomly sample a subset of the dataset
    sampled_indices = np.random.choice(len(train_dataset), size=args.sample_size, replace=False)
    sampled_indices = sampled_indices.tolist()
    print(f"Randomly sampled dataset size: {len(sampled_indices)} images")

    return sampled_indices


def gist_sample_cifar10(args):
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("Sampling CIFAR-10 dataset using GIST...")

    # Load the CIFAR-10 training dataset
    train_dataset = torchvision.datasets.CIFAR10(root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'), train=True, download=True, transform=training_transform)

    # Sample the dataset using GIST
    sampled_indices = gist_sample(train_dataset, args.sample_size)
    sampled_indices = sampled_indices.tolist()
    print(f"GIST sampled dataset size: {len(sampled_indices)} images")

    return sampled_indices


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    channels = [16, 32, 64]

    print(f"Hello welcome to Sampling of CIFAR-10 dataset! Today's date is {date.today()}")
    # Get sampled indices from the chosen sampling method
    if args.sampling_method == 'random':
        sampled_indices = random_sample_cifar10(args)
    elif args.sampling_method == 'stratified':
        sampled_indices = stratified_sample_cifar10(args)
    elif args.sampling_method == 'gist':
        sampled_indices = gist_sample_cifar10(args)

    # Build the sampled dataset from the original training set
    train_dataset = torchvision.datasets.CIFAR10(root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'), train=True, download=True, transform=training_transform)
    sampled_dataset = torch.utils.data.Subset(train_dataset, sampled_indices)

    # Split the sampled dataset into training and validation sets
    train_size = int(0.8 * len(sampled_dataset))
    val_size = len(sampled_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(sampled_dataset, [train_size, val_size])
    
    if args.export_sampled:
        print(f"Exporting {len(sampled_indices)} sampled CIFAR-10 images to {args.export_dir} ...")
        export_cifar10_images_as_bin(
            output_dir=args.export_dir,
            sample_indices=sampled_indices,
            dataset_name='train',
            labels_csv_name='labels.csv',
        )
        print("Export complete.")

    # Create data loaders
    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
    # Initialize model
    model = ResNet20(channel_values=channels, num_classes=10).to(device)

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=5e-4)

    # Train the model
    train_model_function(model, train_loader, criterion, optimizer, args.epochs, device)
    
    # Evaluate the model on the test set
    test_dataset = torchvision.datasets.CIFAR10(root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'), train=False, download=True, transform=validation_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True) 

    # split dataset
    # test_subset, val_subset = random_split(test_dataset, [0.8, 0.2])
    # # create loaders
    # test_loader = DataLoader(test_subset, batch_size=args.batch_size, shuffle=False)
    # val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)

    predictions, accuracy = inference_model_function(model, test_loader, device)
    print(f"Test Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--learning_rate', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--sample_size', type=int, default=10000)
    parser.add_argument('--sampling_method', type=str, default='random', choices=['random', 'stratified', 'gist'], help='Sampling method to use')
    parser.add_argument('--export_sampled', action='store_true', help='Export sampled images to binary files')
    parser.add_argument('--export_dir', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets', 'exported_samples'), help='Directory where sampled bin files are written')
    args = parser.parse_args()
    main(args)