import torch
from torchvision import datasets, transforms,models
import matplotlib.pyplot as plt
from torch import nn, optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
from collections import OrderedDict
from PIL import Image
import numpy as np
import argparse
import os

def get_input_args():

    parser = argparse.ArgumentParser(description='Train a new network on a data set')
    
    parser.add_argument('data_directory', type=str, help='Directory containing the training data')
    parser.add_argument('--save_dir', type=str, default='./', help='Directory to save checkpoints')
    parser.add_argument('--arch', type=str, default='vgg13', choices=['vgg11', 'vgg13', 'vgg16', 'vgg19','densenet121', 'densenet169', 'densenet201','resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152','alexnet'], help='Model architecture (default: vgg13)')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate for training')
    parser.add_argument('--hidden_units', type=int, default=512, help='Number of hidden units in the classifier')
    parser.add_argument('--epochs', type=int, default=2, help='Number of epochs for training')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu','cuda','mps'],help='Select available device')
    
    return parser.parse_args()

def save_model(model,optimizer,criterion,class_to_idx,args):
    model.class_to_idx =class_to_idx
    
    # Replace the classifier in the model
    if args.arch.startswith('resnet'):
        classifier = model.fc
    else:
        classifier = model.classifier 

    checkpoint = {
        'architecture': args.arch,
        'epochs': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'class_to_idx': model.class_to_idx,
        'classifier': classifier,
        'optimizer': optimizer,
        'criterion': criterion,
    }
    
    torch.save(checkpoint, os.path.join(args.save_dir, f'checkpoint_{args.arch}.pth'))

def get_model(arch, hidden_units):
    # VGG models
    if arch in ['vgg11', 'vgg13', 'vgg16', 'vgg19']:
        model = getattr(models, arch)(pretrained=True)
        in_features = model.classifier[0].in_features
    # DenseNet models
    elif arch in ['densenet121', 'densenet169', 'densenet201']:
        model = getattr(models, arch)(pretrained=True)
        in_features = model.classifier.in_features
    # ResNet models
    elif arch in ['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152']:
        model = getattr(models, arch)(pretrained=True)
        in_features = model.fc.in_features
    # AlexNet
    elif arch == 'alexnet':
        model = models.alexnet(pretrained=True)
        in_features = model.classifier[1].in_features
    else:
        print(f"Architecture {arch} not recognized, defaulting to vgg13.")
        model = models.vgg13(pretrained=True)
        in_features = model.classifier[0].in_features

    # Freeze parameters
    for param in model.parameters():
        param.requires_grad = False

    # Define the new classifier
    classifier = nn.Sequential(OrderedDict([
        ('fc1', nn.Linear(in_features, hidden_units)),
        ('relu', nn.ReLU()),
        ('dropout', nn.Dropout(p=0.2)),
        ('fc2', nn.Linear(hidden_units, 102)),
        ('output', nn.LogSoftmax(dim=1))
    ]))

    # Replace the classifier in the model
    if arch.startswith('resnet'):
        model.fc = classifier
        classifier_parameters = model.fc.parameters()
    else:
        model.classifier = classifier
        classifier_parameters = model.classifier.parameters()

    return model, classifier_parameters


def main():
    args = get_input_args()
    
    # Check device
    device = None
    if args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "mps":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device("cpu")

    print(f"Using {device} for training")
    
    # Load data
    train_dir = os.path.join(args.data_directory, 'train')
    valid_dir = os.path.join(args.data_directory, 'valid')
    test_dir = os.path.join(args.data_directory, 'test')
    # Define your transforms for the training, validation, and testing sets
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        'valid': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    }

    # Load the datasets with ImageFolder
    image_datasets = {
        'train': datasets.ImageFolder(root=train_dir, transform=data_transforms['train']),
        'valid': datasets.ImageFolder(root=valid_dir, transform=data_transforms['valid']),
        'test': datasets.ImageFolder(root=test_dir, transform=data_transforms['test'])
    }

    # Using the image datasets and the trainforms, define the dataloaders
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=64, shuffle=True),
        'valid': DataLoader(image_datasets['valid'], batch_size=64, shuffle=True),
        'test': DataLoader(image_datasets['test'], batch_size=64, shuffle=True)
    }

    # Load Pretrained model and replace classifier
    model, classifier_params = get_model(args.arch,args.hidden_units)

    # Define loss and optimizer
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(classifier_params, lr=args.learning_rate)

    model.to(device)

    # Training the network
    epochs = args.epochs
    print("Training Loop Started")

    for epoch in range(epochs):
        train_loss = 0
        train_accuracy = 0
        
        # Training loop
        model.train()
        for inputs, labels in dataloaders['train']:
            # Move input and label tensors to the default device
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            logps = model.forward(inputs)
            loss = criterion(logps, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
            
        # Calculate Training Accuracy on the trained network,
        model.eval()
        train_loss = 0
        train_accuracy = 0
        with torch.no_grad():
            for inputs, labels in dataloaders['train']:
                inputs, labels = inputs.to(device), labels.to(device)
                logps = model.forward(inputs)
                batch_loss = criterion(logps, labels)
                train_loss += batch_loss.item()
                
                # Calculate training accuracy
                ps = torch.exp(logps)
                top_p, top_class = ps.topk(1, dim=1)
                equals = top_class == labels.view(*top_class.shape)
                train_accuracy += torch.mean(equals.type(torch.FloatTensor)).item()
        
        # Validation loop
        valid_loss = 0
        valid_accuracy = 0
        with torch.no_grad():
            for inputs, labels in dataloaders['valid']:
                inputs, labels = inputs.to(device), labels.to(device)
                logps = model.forward(inputs)
                batch_loss = criterion(logps, labels)
                valid_loss += batch_loss.item()
                
                # Calculate validation accuracy
                ps = torch.exp(logps)
                top_p, top_class = ps.topk(1, dim=1)
                equals = top_class == labels.view(*top_class.shape)
                valid_accuracy += torch.mean(equals.type(torch.FloatTensor)).item()
        
        # Calculate averages
        train_loss /= len(dataloaders['train'])
        train_accuracy /= len(dataloaders['train'])
        valid_loss /= len(dataloaders['valid'])
        valid_accuracy /= len(dataloaders['valid'])
        
        print(f"Epoch: {epoch+1}/{epochs} -- "
            f"Train loss: {train_loss:.3f} -- "
            f"Train accuracy: {train_accuracy:.3f} -- "
            f"Validation loss: {valid_loss:.3f} -- "
            f"Validation accuracy: {valid_accuracy:.3f}")
        
        # Save the checkpoint
        save_model(model,optimizer,criterion,image_datasets['train'].class_to_idx,args)
        
    # Test on trained network
    # Calculate Training Accuracy on the trained network,
    model.eval()
    test_loss = 0
    test_accuracy = 0
    with torch.no_grad():
        for inputs, labels in dataloaders['test']:
            inputs, labels = inputs.to(device), labels.to(device)
            logps = model.forward(inputs)
            batch_loss = criterion(logps, labels)
            test_loss += batch_loss.item()

            # Calculate training accuracy
            ps = torch.exp(logps)
            top_p, top_class = ps.topk(1, dim=1)
            equals = top_class == labels.view(*top_class.shape)
            test_accuracy += torch.mean(equals.type(torch.FloatTensor)).item()

    test_loss /= len(dataloaders['test'])
    test_accuracy /= len(dataloaders['test'])

    print(f"Test loss: {test_loss:.3f} -- "
        f"Test accuracy: {test_accuracy:.3f}")
    
    

if __name__ == "__main__":
    main()
