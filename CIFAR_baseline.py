#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from models.Nets import MLP
import os

def load_cifar10_data():
    """
    Load CIFAR-10 dataset with appropriate transforms
    """
    # Data preprocessing
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    # Load datasets
    dataset_train = torchvision.datasets.CIFAR10(
        root='./data/cifar', train=True, download=True, transform=transform_train)
    dataset_test = torchvision.datasets.CIFAR10(
        root='./data/cifar', train=False, download=True, transform=transform_test)
    
    return dataset_train, dataset_test

def create_mlp_model(input_dim, output_dim):
    """
    Create MLP model for CIFAR-10
    """
    # CIFAR-10 images are 32x32x3, so input dimension is 32*32*3 = 3072
    model = MLP(dim_in=input_dim, dim_out=output_dim)
    return model

def train_model(model, train_loader, test_loader, device, epochs=50, lr=0.01, momentum=0.0):
    """
    Simple training function for MLP on CIFAR-10
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    
    train_losses = []
    train_accuracies = []
    test_accuracies = []
    
    print("Starting training...")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch: {epoch+1}/{epochs} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                      f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')
        
        # Calculate training accuracy
        train_accuracy = 100. * correct / total
        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        train_accuracies.append(train_accuracy)
        
        # Testing phase
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, predicted = output.max(1)
                test_total += target.size(0)
                test_correct += predicted.eq(target).sum().item()
        
        test_accuracy = 100. * test_correct / test_total
        test_accuracies.append(test_accuracy)
        
        print(f'Epoch {epoch+1}/{epochs}: Train Loss: {avg_loss:.4f}, '
              f'Train Acc: {train_accuracy:.2f}%, Test Acc: {test_accuracy:.2f}%')
    
    return model, train_losses, train_accuracies, test_accuracies

def plot_training_results(train_losses, train_accuracies, test_accuracies, save_path='./results/figures/'):
    """
    Plot training results
    """
    os.makedirs(save_path, exist_ok=True)
    
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(15, 5))
    
    # Plot training loss
    plt.subplot(1, 3, 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot training accuracy
    plt.subplot(1, 3, 2)
    plt.plot(epochs, train_accuracies, 'g-', label='Training Accuracy')
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    # Plot test accuracy
    plt.subplot(1, 3, 3)
    plt.plot(epochs, test_accuracies, 'r-', label='Test Accuracy')
    plt.title('Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'cifar10_mlp_training.png'))
    plt.show()

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set random seed - using same as RSMA_HFL_CIFAR
    torch.manual_seed(1)  # same as args.seed
    np.random.seed(1)
    
    # Load CIFAR-10 data
    print("Loading CIFAR-10 dataset...")
    dataset_train, dataset_test = load_cifar10_data()
    
    # Create data loaders - using same parameters as RSMA_HFL_CIFAR
    train_loader = DataLoader(dataset_train, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(dataset_test, batch_size=256, shuffle=False, num_workers=2)  # test batch size = 256
    
    # Create MLP model
    input_dim = 32 * 32 * 3  # 3072 (CIFAR-10: 32x32x3)
    output_dim = 10  # CIFAR-10 has 10 classes
    
    print(f"Creating MLP model with input_dim={input_dim}, output_dim={output_dim}")
    model = create_mlp_model(input_dim, output_dim)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Training parameters - using same parameters as RSMA_HFL_CIFAR
    epochs = 50  # same as args.epochs
    learning_rate = 0.01  # same as args.lr
    momentum = 0.0  # same as args.momentum
    
    print(f"Training for {epochs} epochs with learning rate {learning_rate}, momentum {momentum}")
    
    # Train the model
    trained_model, train_losses, train_accuracies, test_accuracies = train_model(
        model, train_loader, test_loader, device, epochs, learning_rate, momentum
    )
    
    # Final evaluation
    print("\nFinal Results:")
    print(f"Final Training Loss: {train_losses[-1]:.4f}")
    print(f"Final Training Accuracy: {train_accuracies[-1]:.2f}%")
    print(f"Final Test Accuracy: {test_accuracies[-1]:.2f}%")
    
    # Plot results
    print("Plotting training results...")
    plot_training_results(train_losses, train_accuracies, test_accuracies)
    
    # Save model
    save_path = './save_cifar/'
    os.makedirs(save_path, exist_ok=True)
    torch.save(trained_model.state_dict(), os.path.join(save_path, 'cifar10_mlp_model.pt'))
    print(f"Model saved to {save_path}")
    
    return trained_model, train_losses, train_accuracies, test_accuracies

if __name__ == '__main__':
    main()
