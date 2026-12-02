import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from sklearn.model_selection import train_test_split


# Configuration constants
BATCH_SIZE = 64
N_FEAT = 28
MNIST_DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets')


def mnist_load_data(data_root=MNIST_DATA_ROOT):
    """
    Load MNIST dataset with proper transforms.
    
    Args:
        data_root: Root directory for MNIST data
        
    Returns:
        tuple: (train_dataset, test_dataset)
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.1307,), std=(0.3081,))
    ])

    train_dataset = torchvision.datasets.MNIST(
        root=data_root,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = torchvision.datasets.MNIST(
        root=data_root,
        train=False,
        download=True,
        transform=transform,
    )

    return train_dataset, test_dataset


def mnist_create_data_loaders(train_dataset, test_dataset, batch_size=BATCH_SIZE):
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


def mnist_get_features_and_labels(train_dataset):
    """
    Extract features and labels from MNIST dataset.
    
    Args:
        train_dataset: Training dataset
        
    Returns:
        tuple: (x_train, x_test, y_train, y_test)
    """
    mnist_features = train_dataset.data.numpy().reshape(-1, N_FEAT, N_FEAT)
    mnist_labels = train_dataset.targets.numpy()

    # Reshape and expand dimensions
    x_train_mnist = np.expand_dims(mnist_features, 1)
    x_train_mnist = x_train_mnist.reshape(-1, N_FEAT, N_FEAT)

    # Split the MNIST data into train and test sets
    x_train, x_test, y_train, y_test = train_test_split(
        x_train_mnist, mnist_labels, shuffle=True, random_state=42
    )
    x_train = x_train.astype('float64')

    print("Shape of x_train from MNIST:", x_train.shape)
    print("Shape of x_test from MNIST:", x_test.shape)

    return x_train, x_test, y_train, y_test
