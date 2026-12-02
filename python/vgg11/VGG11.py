import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tqdm
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os


# This is the training function. Train, show the loss and accuracy for every epoch.
def train_model_function(model, train_loader, criterion, optimizer, num_epochs=10, device='cpu'):
    model.to(device)  # Move the model to the specified device (GPU or CPU)
    
    # Lists to store loss and accuracy for each epoch
    epoch_losses = []
    epoch_accuracies = []
    schedular = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0)
    # schedular = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5)

    # Training loop
    for epoch in range(num_epochs):
        model.train()  # Set the model to training mode
        running_loss = 0.0
        correct = 0  # Track correct predictions
        total = 0    # Track total number of images
        
        # Create a tqdm progress bar for the training process
        progress_bar = tqdm.tqdm(enumerate(train_loader), total=len(train_loader), desc=f'Epoch {epoch+1}/{num_epochs}')
        
        # Iterate through the batches of the training dataset
        for batch_idx, (inputs, targets) in progress_bar:
            
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Accumulate loss for the epoch and calculate the
            running_loss += loss.item()
            
            # Calculate accuracy for this batch
            _, predicted = torch.max(outputs, 1)  # Get the class with the highest score
            correct += (predicted == targets).sum().item()  # Count correct predictions
            total += targets.size(0)  # Count total images processed
            
            # Update tqdm progress bar with loss and accuracy
            # progress_bar.set_postfix(loss=loss.item(), accuracy=correct / total * 100)
        
        # Calculate average loss and accuracy for this epoch
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct / total * 100  # Convert to percentage
        
        # Store the loss and accuracy
        epoch_losses.append(epoch_loss)
        epoch_accuracies.append(epoch_accuracy)
        schedular.step()
        
   
        # Print statistics for each epoch
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.2f}%')
    
    print('Training completed!')
    
    # Return the losses and accuracies
    return epoch_losses, epoch_accuracies


# Inference function
def inference_model_function(model, data_loader, device='cpu'):
    model.to(device)  # Move the model to the specified device (CPU or GPU)
    model.eval()  # Set the model to evaluation mode (turns off dropout, batch norm, etc.)
    
    correct = 0
    total = 0
    predictions = []
    with torch.no_grad():
        for inputs, labels in data_loader: 
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Forward pass through the model
            outputs = model(inputs)
            
            # Get the predicted class and accumilate (with the highest score)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            predictions.extend(predicted.cpu().numpy())
    
    # Calculate accuracy
    accuracy = (correct / total )* 100  # Multiply by 100 to get percentage
    return predictions, accuracy

def predict_single_image_function(model, image, device='cpu'):
    """Predict the class of a single image."""
    # Set the model to evaluation mode
    model.to(device)
    model.eval()
    with torch.no_grad():
        output = model(image.unsqueeze(0))
        _, predicted = torch.max(output, 1)
    return predicted.item()

#device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = 64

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

test_dataset = torchvision.datasets.CIFAR10(
    root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'),
    train=False,
    download=True,
    transform=validation_transform,
)

# Extract data and labels
cifar10_features = train_dataset.data  # This is already in shape (N, 32, 32, 3)
cifar10_labels = np.array(train_dataset.targets)  # Targets are in a list, convert to numpy array

# Split the CIFAR-10 data into train and test sets using sklearn's train_test_split
x_train, x_test, y_train, y_test = train_test_split(
    cifar10_features, cifar10_labels, test_size=0.2, shuffle=True, random_state=42
)

# Convert to float64 if necessary (PyTorch expects float32, so double-check your needs)
x_train = x_train.astype('float64')
x_test = x_test.astype('float64')

# Check the shapes of the train and test sets
print("Shape of x_train:", x_train.shape)  # Should be (num_train_samples, 32, 32, 3)
print("Shape of x_test:", x_test.shape)    # Should be (num_test_samples, 32, 32, 3)
print("Shape of y_train:", y_train.shape)  # Should be (num_train_samples,)
print("Shape of y_test:", y_test.shape)    # Should be (num_test_samples,)

train_loader = torch.utils.data.DataLoader(train_dataset,
                            batch_size=batch_size,
                            shuffle=True
                            )

test_loader = torch.utils.data.DataLoader(test_dataset,
                                    batch_size=batch_size,
                                    shuffle=False
                                    )

# Define the VGG-11 Model in PyTorch
class VGG11(nn.Module):
    def __init__(self, channel_values, num_classes=10):
        super(VGG11, self).__init__()
        
        # Define the convolutional layers
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=channel_values[0], kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channel_values[0])
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(in_channels=channel_values[0], out_channels=channel_values[1], kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channel_values[1])
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv3 = nn.Conv2d(in_channels=channel_values[1], out_channels=channel_values[2], kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(channel_values[2])
        
        self.conv4 = nn.Conv2d(in_channels=channel_values[2], out_channels=channel_values[2], kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(channel_values[2])
        self.pool3 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv5 = nn.Conv2d(in_channels=channel_values[2], out_channels=channel_values[3], kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(channel_values[3])
        
        self.conv6 = nn.Conv2d(in_channels=channel_values[3], out_channels=channel_values[3], kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(channel_values[3])
        self.pool4 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv7 = nn.Conv2d(in_channels=channel_values[3], out_channels=channel_values[3], kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(channel_values[3])
        
        self.conv8 = nn.Conv2d(in_channels=channel_values[3], out_channels=channel_values[3], kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(channel_values[3])
        self.pool5 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers (classifier part)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(channel_values[3]*1*1, channel_values[4])
        self.fc2 = nn.Linear(channel_values[4], channel_values[4])
        self.fc3 = nn.Linear(channel_values[4], num_classes)

    def forward(self, x):
        # Convolutional and pooling layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.pool3(x)
        
        x = self.conv5(x)
        x = self.bn5(x)
        x = F.relu(x)
        
        x = self.conv6(x)
        x = self.bn6(x)
        x = F.relu(x)
        x = self.pool4(x)
        
        x = self.conv7(x)
        x = self.bn7(x)
        x = F.relu(x)
        
        x = self.conv8(x)
        x = self.bn8(x)
        x = F.relu(x)
        x = self.pool5(x)
        
        # Flatten and fully connected layers
        x = self.flatten(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        
        return x

no_epochs = 350
learning_rate = 0.002
channel_values = [64, 128, 256, 512, 4096]
channel_values = [x//4 for x in channel_values]
print(channel_values)
num_classes = 10
model = VGG11(channel_values, num_classes)
# Define the loss function and optimizer
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
# # optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4, nesterov=True)
# epoch_losses, epoch_accuracies = train_model_function(model, train_loader, criterion, optimizer, num_epochs=no_epochs, device=device)

# current_date = datetime.now().strftime('%Y-%m-%d')
# save_path = f'./../models/vgg11_{current_date}.pth'
# torch.save(model.state_dict(), save_path)
# print(f"\nmodel saved at {save_path}")

save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'vgg11_2025-01-24.pth')
model.load_state_dict(torch.load(save_path), strict=False)
predictions, accuracy = inference_model_function(model, test_loader, device=device)
print(f'Inference Accuracy: {accuracy:.2f}%')

# Load 10 images from the MNIST dataset
test_loader = DataLoader(test_dataset, batch_size=10, shuffle=False)
# Predict and display the result for each image in the batch
for batch_idx, (images, targets) in enumerate(test_loader):
	print(f'Batch {batch_idx + 1}')
	for idx in range(len(images)):
		image = images[idx]
		target = targets[idx].item()
		predicted_class = predict_single_image_function(model, image, device='cpu')
		if(target != predicted_class):
			print(f'Wrong Prediction for Image {idx + 1} - True Label: {target}, Predicted Label: {predicted_class}')
		else:
			print(f'Image {idx + 1} - True Label: {target}, Predicted Label: {predicted_class}')
	break