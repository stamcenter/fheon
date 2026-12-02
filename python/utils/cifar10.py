
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tqdm
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os
from utils.cifar10_export import export_cifar10_images_as_bin

batch_size = 32
#transform the data and load it into the training and test dataset. 
training_transform = transforms.Compose(
            [
            transforms.RandomCrop(padding=4, size=32),
			transforms.RandomHorizontalFlip(),
			transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])     
        ])
validation_transform = transforms.Compose(
            [
			transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])     
        ])

train_dataset = torchvision.datasets.CIFAR10(
    root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'), 
    train=True,
    download=True,
    transform=training_transform,
)

val_dataset = torchvision.datasets.CIFAR10(
    root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'),
    train=True,
    download=False,
    transform=validation_transform,
)

test_dataset = torchvision.datasets.CIFAR10(
    root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'),
    train=False,
    download=True,
    transform=validation_transform,
)

# Split the indices for training and validation
train_indices, val_indices = train_test_split(
    range(len(train_dataset)), train_size=0.8, test_size=0.2, shuffle=True, random_state=42
)

# Create subsets
train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(val_dataset, val_indices)

print(f"Train subset size: {len(train_subset)}")
print(f"Validation subset size: {len(val_subset)}")
print(f"Test dataset size: {len(test_dataset)}")

train_loader = torch.utils.data.DataLoader(train_subset,
                                    batch_size=batch_size,
                                    shuffle=True
                            )

val_loader = torch.utils.data.DataLoader(val_subset,
                                    batch_size=batch_size,
                                    shuffle=False
                            )

test_loader = torch.utils.data.DataLoader(test_dataset,
                                    batch_size=batch_size,
                                    shuffle=False
                            )
