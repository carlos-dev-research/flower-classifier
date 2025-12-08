import torch
from torchvision import models, transforms
from torch import nn, optim
from PIL import Image
import numpy as np
import argparse
import json
import os
import matplotlib.pyplot as plt

def get_input_args():
    parser = argparse.ArgumentParser(description='Predict flower name from an image with probability.')
    
    parser.add_argument('input', type=str, help='Path to the input image')
    parser.add_argument('checkpoint', type=str, help='Path to the model checkpoint')
    parser.add_argument('--top_k', type=int, default=5, help='Return top K most likely classes')
    parser.add_argument('--category_names', type=str, help='Path to a JSON file mapping categories to names')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu','cuda','mps'],help='Select available device')    
    return parser.parse_args()



def load_checkpoint(filepath):
    # Load the checkpoint
    checkpoint = torch.load(filepath, map_location=torch.device('cpu'), weights_only=False)
    
    # Rebuild the model
    arch = checkpoint.get('architecture')
    
    if arch in ['vgg11', 'vgg13', 'vgg16', 'vgg19', 'densenet121', 'densenet169', 'densenet201', 'alexnet']:
        model = getattr(models, arch)(pretrained=True)
        model.classifier = checkpoint['classifier']
    elif arch in ['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152']:
        model = getattr(models, arch)(pretrained=True)
        model.fc = checkpoint['classifier']
    else:
        raise Exception("No valid pretrained model specified in checkpoint")
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Attach the class-to-index mapping
    model.class_to_idx = checkpoint['class_to_idx']
    
    return model

def process_image(image):
    ''' Scales, crops, and normalizes a PIL image for a PyTorch model,
        returns an Numpy array
    '''
    
    # Process a PIL image for use in a PyTorch model
    # Resize the image where the shortest side is 256 pixels, keeping the aspect ratio
    image = Image.open(image).convert('RGB')
    width, height = image.size
    if width < height:
        new_width = 256
        new_height = int((256 / width) * height)
    else:
        new_height = 256
        new_width = int((256 / height) * width)
    image = image.resize((new_width, new_height))

    # Crop out the center 224x224 portion of the image
    left = (new_width - 224) / 2
    top = (new_height - 224) / 2
    right = left + 224
    bottom = top + 224
    image = image.crop((left, top, right, bottom))

    # Convert the image to a Numpy array and normalize
    np_image = np.array(image) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    np_image = (np_image - mean) / std

    # Reorder dimensions to make the color channel the first dimension
    np_image = np_image.transpose((2, 0, 1))

    # Convert the Numpy array to a PyTorch tensor
    tensor_image = torch.from_numpy(np_image).float()

    return tensor_image

def imshow(image, ax=None, title=None):
    """Imshow for Tensor."""
    if ax is None:
        fig, ax = plt.subplots()
    
    # PyTorch tensors assume the color channel is the first dimension
    # but matplotlib assumes is the third dimension
    image = image.numpy().transpose((1, 2, 0))
    
    # Undo preprocessing
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = std * image + mean
    
    # Image needs to be clipped between 0 and 1 or it looks like noise when displayed
    image = np.clip(image, 0, 1)
    
    ax.imshow(image)
    
    return ax

def predict(image_path, model, topk=5, device='cpu'):
    ''' Predict the class (or classes) of an image using a trained deep learning model. '''
    
    # Process the image
    image = process_image(image_path)
    
    # Convert the image to a PyTorch tensor and add a batch dimension
    image = image.unsqueeze(0).to(device)
    
    # Set the model to evaluation mode
    model.to(device)
    model.eval()
    
    # Turn off gradients to speed up this part
    with torch.no_grad():
        # Forward pass through the model to get the log probabilities
        logps = model.forward(image)
        
    # Convert the log probabilities to actual probabilities
    ps = torch.exp(logps)
    
    # Get the top K probabilities and their indices
    top_p, top_class = ps.topk(topk, dim=1)
    
    # Convert the top probabilities and classes to lists
    top_p = top_p.to('cpu').numpy().squeeze().tolist()
    top_class = top_class.to('cpu').numpy().squeeze().tolist()
    
    # Invert the class_to_idx dictionary to get a mapping from index to class
    idx_to_class = {v: k for k, v in model.class_to_idx.items()}
    
    # Convert indices to actual class labels
    top_class = [idx_to_class[idx] for idx in top_class]
    
    return top_p, top_class

def plot_predictions(image_path, probs, classes, cat_to_name):
    ''' Plot the probabilities for the top K classes along with the input image '''
    # Convert class indices to actual flower names
    flower_names = [cat_to_name[str(cls)] for cls in classes]
    
    # Load and process the image
    image = process_image(image_path)
    
    # Create a plot with two subplots: one for the image, one for the bar chart
    fig, (ax1, ax2) = plt.subplots(figsize=(6, 9), nrows=2)
    
    # Display the image
    imshow(image, ax=ax1)
    ax1.axis('off')
    
    # Display the title as the top flower name
    ax1.set_title(flower_names[0])
    
    # Display the bar chart of probabilities
    y_pos = np.arange(len(flower_names))
    ax2.barh(y_pos, probs)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(flower_names)
    ax2.invert_yaxis()  # Invert y-axis to have the top probability at the top
    
    ax2.set_xlabel('Probability')
    
    plt.tight_layout()
    fig.savefig("prediction.png", dpi=300)
    plt.show()
    

def main():
    args = get_input_args()
    
    # Load the checkpoint
    model = load_checkpoint(args.checkpoint)
    
    # Load category names if provided
    if args.category_names:
        with open(args.category_names, 'r') as f:
            cat_to_name = json.load(f)
    else:
        cat_to_name = None
    
    device = None
    if args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "mps":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device("cpu")
    print(f"Using {device} for inference")


    # Predict the image class
    top_p, top_class = predict(args.input, model, topk=args.top_k, device=device)
    
    # Print the results
    if cat_to_name:
        top_class_names = [cat_to_name[str(cls)] for cls in top_class]
        print("Predicted Classes and Probabilities:")
        for name, prob in zip(top_class_names, top_p):
            print(f"{name}: {prob:.4f}")
    else:
        print("Predicted Classes and Probabilities:")
        for cls, prob in zip(top_class, top_p):
            print(f"{cls}: {prob:.4f}")
    
    # Plot predictions if category names are provided
    if cat_to_name:
        plot_predictions(args.input, top_p, top_class, cat_to_name)

if __name__ == "__main__":
    main()
