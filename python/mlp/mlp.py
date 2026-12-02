import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
import os
import sys

# Add parent directory to path to import utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    mnist_load_data,
    mnist_create_data_loaders,
    mnist_train_model,
    mnist_inference,
    DEVICE,
    MNIST_NUM_EPOCHS as NUM_EPOCHS,
    MNIST_BATCH_SIZE as BATCH_SIZE,
    MNIST_LEARNING_RATE as LEARNING_RATE,
)

from mlpModel import SimpleMLP


# Load datasets and create data loaders
if __name__ == "__main__":
    train_dataset, test_dataset = mnist_load_data()
    train_loader, test_loader = mnist_create_data_loaders(train_dataset, test_dataset, batch_size=BATCH_SIZE)
    
    # Create model, loss function, and optimizer
    model = SimpleMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Train the model
    epoch_losses, epoch_accuracies = mnist_train_model(
        model, train_loader, criterion, optimizer, 
        num_epochs=NUM_EPOCHS, device=DEVICE
    )
    
    # Run inference
    predictions, accuracy = mnist_inference(model, test_loader, device=DEVICE)
    print(f'Inference Accuracy: {accuracy:.2f}%')
    
    # Save the model
    current_date = datetime.now().strftime('%Y-%m-%d')
    models_dir = './../models'
    os.makedirs(models_dir, exist_ok=True)
    save_path = f'{models_dir}/simple_mlp_{current_date}.pth'
    torch.save(model.state_dict(), save_path)
    print(f"\nmodel saved at {save_path}")

