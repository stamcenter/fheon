import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tqdm  # Import tqdm for progress bars
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os


#device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
no_epochs = 200
batch_size = 64
learning_rate = 0.001
N_FEAT = 28


class BasicLeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(in_features=256, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=10)
        
    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = x.flatten(1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x

# Define the Lenet5 Model in Pythorch
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5)
        self.bn1 = nn.BatchNorm2d(6)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.bn2 = nn.BatchNorm2d(16)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(in_features=256, out_features=120)
        self.bn3 = nn.BatchNorm1d(120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.bn4 = nn.BatchNorm1d(84)
        self.fc3 = nn.Linear(in_features=84, out_features=10)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = x.flatten(1)
        x = self.fc1(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x

# This is the training function. Train, show the loss and accuracy for every epoch.
def train_model_function(model, train_loader, criterion, optimizer, num_epochs=10, device='cpu'):
    model.to(device)
    
    # Lists to store loss and accuracy for each epoch
    epoch_losses = []
    epoch_accuracies = []
    
    # Training loop
    for epoch in range(num_epochs):
        model.train() 
        running_loss = 0.0
        correct = 0
        total = 0 
        
        # Create a tqdm progress bar for the training process
        progress_bar = tqdm.tqdm(enumerate(train_loader), total=len(train_loader), desc=f'Epoch {epoch+1}/{num_epochs}')
        
        # Iterate through the batches of the training dataset
        for batch_idx, (inputs, targets) in progress_bar:
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Accumulate loss for the epoch
            running_loss += loss.item()
            
            # Calculate accuracy for this batch
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
            
            # Update tqdm progress bar with loss and accuracy
            progress_bar.set_postfix(loss=loss.item(), accuracy=correct / total * 100)
        
        # Calculate average loss and accuracy for this epoch
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct / total * 100
        
        # Store the loss and accuracy
        epoch_losses.append(epoch_loss)
        epoch_accuracies.append(epoch_accuracy)
        
        # Print statistics for each epoch
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.2f}%')
    
    print('Training completed!')
    
    # Return the losses and accuracies
    return epoch_losses, epoch_accuracies



# Inference function
def inference_model_function(model, data_loader, device='cpu'):
    model.to(device)  # Move the model to the specified device (CPU or GPU)
    model.eval()  # Set the model to evaluation mode (turns off dropout, batch norm, etc.)
    
    correct = 0  # Variable to track the number of correct predictions
    total = 0    # Variable to track the total number of images
    predictions = []
    with torch.no_grad():  # Disable gradient computation for inference
        for inputs, labels in data_loader:  # We need both inputs and labels this time
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Forward pass through the model
            outputs = model(inputs)
            
            # Get the predicted class (with the highest score)
            _, predicted = torch.max(outputs, 1)
            
            # Accumulate total number of images
            total += labels.size(0)
            
            # Accumulate the number of correct predictions
            correct += (predicted == labels).sum().item()
            
            # Store the predictions
            predictions.extend(predicted.cpu().numpy())
    
    # Calculate accuracy
    accuracy = (correct / total )* 100  # Multiply by 100 to get percentage
    
    return predictions, accuracy



#transform the data and load it into the training and test dataset. 
transform = transforms.Compose(
            [transforms.ToTensor(),
            transforms.Normalize(mean=(0.1307,), std=(0.3081,))     
        ])

train_dataset = torchvision.datasets.MNIST(
    root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'), 
    train=True,
    download=True,
    transform=transform,
)

test_dataset = torchvision.datasets.MNIST(
    root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'),
    train=False,
    download=True,
    transform=transform,
)

mnist_features = train_dataset.data.numpy().reshape(-1, N_FEAT, N_FEAT)
mnist_labels = train_dataset.targets.numpy()

# Reshape and expand dimensions to match the structure of load_digits dataset
x_train_mnist = np.expand_dims(mnist_features, 1)
x_train_mnist = x_train_mnist.reshape(-1, N_FEAT, N_FEAT)

# Split the MNIST data into train and test sets
x_train, x_test, y_train, y_test = train_test_split(
    x_train_mnist,  mnist_labels, shuffle=True, random_state=42)
x_train = x_train.astype('float64')

print("Shape of x_train from MNIST:", x_train.shape)
print("Shape of x_test from MNIST:", x_test.shape)


train_loader = torch.utils.data.DataLoader(train_dataset,
                            batch_size=batch_size,
                            shuffle=True)

test_loader = torch.utils.data.DataLoader(test_dataset,
                                    batch_size=batch_size,
                                    shuffle=False)


# Define the loss function and optimizer
model = LeNet5()
criterion = nn.CrossEntropyLoss()  # Cross entropy loss for classification
optimizer = optim.Adam(model.parameters(), lr=learning_rate)  # Adam optimizer
epoch_losses, epoch_accuracies = train_model_function(model, train_loader, criterion, optimizer, num_epochs=no_epochs, device=device)


redictions, accuracy = inference_model_function(model, test_loader, device=device)
print(f'Inference Accuracy: {accuracy:.2f}%')

current_date = datetime.now().strftime('%Y-%m-%d')
models_dir = './../models'
os.makedirs(models_dir, exist_ok=True)
save_path = f'{models_dir}/lenet5_bn_{current_date}.pth'
torch.save(model.state_dict(), save_path)
print(f"\nmodel saved at {save_path}")
