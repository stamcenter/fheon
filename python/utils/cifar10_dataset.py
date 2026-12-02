import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from sklearn.model_selection import train_test_split


# Configuration constants
BATCH_SIZE = 32
NUM_CLASSES = 10
CIFAR10_DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets')

# Transform configurations
TRAINING_TRANSFORM = transforms.Compose([
    transforms.RandomCrop(padding=4, size=32),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
])

VALIDATION_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
])


def cifar10_load_data(data_root=CIFAR10_DATA_ROOT):
    """
    Load CIFAR-10 dataset with proper transforms.
    
    Args:
        data_root: Root directory for CIFAR-10 data
        
    Returns:
        tuple: (train_dataset, test_dataset)
    """
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_root,
        train=True,
        download=True,
        transform=TRAINING_TRANSFORM,
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=data_root,
        train=False,
        download=True,
        transform=VALIDATION_TRANSFORM,
    )

    return train_dataset, test_dataset


def cifar10_create_data_loaders(train_dataset, test_dataset, batch_size=BATCH_SIZE):
    """
    Create train and test data loaders.
    
    Args:
        train_dataset: Training dataset
        test_dataset: Test dataset
        batch_size: Batch size for loading
        
    Returns:
        tuple: (train_loader, test_loader)
    """
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, test_loader


def cifar10_get_features_and_labels(train_dataset):
    """
    Extract features and labels from CIFAR-10 dataset.
    
    Args:
        train_dataset: Training dataset
        
    Returns:
        tuple: (x_train, x_test, y_train, y_test)
    """
    # Extract data and labels
    cifar10_features = train_dataset.data  # Shape: (N, 32, 32, 3)
    cifar10_labels = np.array(train_dataset.targets)

    # Split the CIFAR-10 data into train and test sets
    x_train, x_test, y_train, y_test = train_test_split(
        cifar10_features, cifar10_labels, test_size=0.2, shuffle=True, random_state=42
    )

    # Convert to float64
    x_train = x_train.astype('float64')
    x_test = x_test.astype('float64')

    print("Shape of x_train:", x_train.shape)
    print("Shape of x_test:", x_test.shape)
    print("Shape of y_train:", y_train.shape)
    print("Shape of y_test:", y_test.shape)

    return x_train, x_test, y_train, y_test
