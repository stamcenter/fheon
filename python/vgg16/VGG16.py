import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
from torch.utils.data import DataLoader
import torch.optim as optim
from datetime import datetime

if '__file__' in globals():
    script_dir = os.path.dirname(__file__)
else:
    script_dir = os.getcwd()

sys.path.append(os.path.join(script_dir, '../'))

from utils.train import train_model_function, inference_model_function, predict_single_image_function
from utils.cifar10 import train_loader, test_loader, test_dataset

#device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
no_epochs = 350
batch_size = 32
learning_rate = 0.002

class VGG16(nn.Module):
    def __init__(self, channel_values, num_classes=10):
        super(VGG16, self).__init__()
        
        # Define the convolutional layers
        self.conv1 = nn.Conv2d(3, channel_values[0], kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channel_values[0])
        self.conv2 = nn.Conv2d(channel_values[0], channel_values[0], kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channel_values[0])
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv3 = nn.Conv2d(channel_values[0], channel_values[1], kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(channel_values[1])
        self.conv4 = nn.Conv2d(channel_values[1], channel_values[1], kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(channel_values[1])
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv5 = nn.Conv2d(channel_values[1], channel_values[2], kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(channel_values[2])
        self.conv6 = nn.Conv2d(channel_values[2], channel_values[2], kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(channel_values[2])
        self.conv7 = nn.Conv2d(channel_values[2], channel_values[2], kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(channel_values[2])
        self.pool3 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv8 = nn.Conv2d(channel_values[2], channel_values[3], kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(channel_values[3])
        self.conv9 = nn.Conv2d(channel_values[3], channel_values[3], kernel_size=3, padding=1)
        self.bn9 = nn.BatchNorm2d(channel_values[3])
        self.conv10 = nn.Conv2d(channel_values[3], channel_values[3], kernel_size=3, padding=1)
        self.bn10 = nn.BatchNorm2d(channel_values[3])
        self.pool4 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv11 = nn.Conv2d(channel_values[3], channel_values[4], kernel_size=3, padding=1)
        self.bn11 = nn.BatchNorm2d(channel_values[4])
        self.conv12 = nn.Conv2d(channel_values[4], channel_values[4], kernel_size=3, padding=1)
        self.bn12 = nn.BatchNorm2d(channel_values[4])
        self.conv13 = nn.Conv2d(channel_values[4], channel_values[4], kernel_size=3, padding=1)
        self.bn13 = nn.BatchNorm2d(channel_values[4])
        self.pool5 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers (classifier part)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(channel_values[4] * 1 * 1, channel_values[5])
        self.fc2 = nn.Linear(channel_values[5], channel_values[5])
        self.fc3 = nn.Linear(channel_values[5], num_classes)


    def forward(self, x):
        # Convolutional and pooling layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        x = self.conv5(x)
        x = self.bn5(x)
        x = F.relu(x)
        x = self.conv6(x)
        x = self.bn6(x)
        x = F.relu(x)
        x = self.conv7(x)
        x = self.bn7(x)
        x = F.relu(x)
        x = self.pool3(x)
        
        x = self.conv8(x)
        x = self.bn8(x)
        x = F.relu(x)
        x = self.conv9(x)
        x = self.bn9(x)
        x = F.relu(x)
        x = self.conv10(x)
        x = self.bn10(x)
        x = F.relu(x)
        x = self.pool4(x)
        
        x = self.conv11(x)
        x = self.bn11(x)
        x = F.relu(x)
        x = self.conv12(x)
        x = self.bn12(x)
        x = F.relu(x)
        x = self.conv13(x)
        x = self.bn13(x)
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
    
channel_values = [64, 128, 256, 512, 512, 4096]
channel_values = [x//4 for x in channel_values]
print(channel_values)
num_classes = 10
model = VGG16(channel_values, num_classes)
# Define the loss function and optimizer
# criterion = nn.CrossEntropyLoss() 
# optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4) 
# epoch_losses, epoch_accuracies = train_model_function(model, train_loader, criterion, optimizer, num_epochs=no_epochs, device=device)

# current_date = datetime.now().strftime('%Y-%m-%d')
# save_path = f'./../models/vgg16_{current_date}.pth'
# torch.save(model.state_dict(), save_path)
# print(f"\nmodel saved at {save_path}")

save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'vgg16_2025-01-25.pth')
model.load_state_dict(torch.load(save_path), strict=False)
predictions, accuracy = inference_model_function(model, test_loader, device=device)
print(f'Inference Accuracy: {accuracy:.2f}%')

# predictions, accuracy = inference_model_function(model, test_loader, device=device)
# print(f'Inference Accuracy: {accuracy:.2f}%')

# Load 10 images from the CIFAR-10 dataset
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