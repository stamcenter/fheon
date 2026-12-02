import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
import os
import sys

# Add parent directory to path to import utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    cifar10_load_data,
    cifar10_create_data_loaders,
    cifar10_train_model,
    cifar10_inference,
    DEVICE,
    CIFAR10_NUM_EPOCHS as NUM_EPOCHS,
    CIFAR10_BATCH_SIZE as BATCH_SIZE,
    CIFAR10_LEARNING_RATE as LEARNING_RATE,
    NUM_CLASSES,
)

from resnet20Model import ResNet20


def predict_single_image_function(model, image, device='cpu'):
    """Predict the class of a single image."""
    model.to(device)
    model.eval()
    with torch.no_grad():
        output = model(image.unsqueeze(0))
        _, predicted = torch.max(output, 1)
    return predicted.item()


# Configuration
CHANNEL_VALUES = [16, 32, 64]


# Main execution
if __name__ == "__main__":
    # Load datasets and create data loaders
    train_dataset, test_dataset = cifar10_load_data()
    train_loader, test_loader = cifar10_create_data_loaders(
        train_dataset, test_dataset, batch_size=BATCH_SIZE
    )
    
    # Create model
    model = ResNet20(CHANNEL_VALUES, NUM_CLASSES)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    # Train the model
    epoch_losses, epoch_accuracies = cifar10_train_model(
        model, train_loader, criterion, optimizer,
        num_epochs=NUM_EPOCHS, device=DEVICE
    )
    
    # Save the model
    current_date = datetime.now().strftime('%Y-%m-%d')
    models_dir = './../models'
    os.makedirs(models_dir, exist_ok=True)
    save_path = f'{models_dir}/resnet20_{current_date}.pth'
    torch.save(model.state_dict(), save_path)
    print(f"\nModel saved at {save_path}")
    
    # Run inference
    predictions, accuracy = cifar10_inference(model, test_loader, device=DEVICE)
    print(f'Inference Accuracy: {accuracy:.2f}%')
