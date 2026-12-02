import torch
import tqdm


# Configuration constants
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_EPOCHS = 350
LEARNING_RATE = 0.002


def cifar10_train_model(model, train_loader, criterion, optimizer,
                        num_epochs=10, device='cpu'):
    """
    Train the model for specified number of epochs with cosine annealing scheduler.
    
    Args:
        model: PyTorch model to train
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        num_epochs: Number of epochs to train
        device: Device to train on ('cpu' or 'cuda')
        
    Returns:
        tuple: (epoch_losses, epoch_accuracies)
    """
    model.to(device)
    
    # Lists to store loss and accuracy for each epoch
    epoch_losses = []
    epoch_accuracies = []
    
    # Cosine annealing scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=0
    )
    
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Create a tqdm progress bar for the training process
        progress_bar = tqdm.tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f'Epoch {epoch+1}/{num_epochs}'
        )
        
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
            progress_bar.set_postfix(
                loss=loss.item(),
                accuracy=correct / total * 100
            )
        
        # Calculate average loss and accuracy for this epoch
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct / total * 100
        
        # Store the loss and accuracy
        epoch_losses.append(epoch_loss)
        epoch_accuracies.append(epoch_accuracy)
        
        # Step the scheduler
        scheduler.step()
        
        # Print statistics for each epoch
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.2f}%')
    
    print('Training completed!')
    
    # Return the losses and accuracies
    return epoch_losses, epoch_accuracies


def cifar10_inference(model, data_loader, device='cpu'):
    """
    Run inference on a dataset.
    
    Args:
        model: PyTorch model to use for inference
        data_loader: DataLoader for test/inference data
        device: Device to run inference on ('cpu' or 'cuda')
        
    Returns:
        tuple: (predictions, accuracy)
    """
    model.to(device)
    model.eval()
    
    correct = 0
    total = 0
    predictions = []
    
    with torch.no_grad():
        for inputs, labels in data_loader:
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
    accuracy = (correct / total) * 100
    
    return predictions, accuracy
