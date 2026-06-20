import os
import cv2
import numpy as np
import random
import torch

def set_seed(seed=42):
    """Sets the random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def preprocess_image(image_path, img_size=(128, 128)):
    """
    Preprocesses an MRI image for the DQN.
    - Loads image
    - Converts to grayscale
    - Resizes to 128x128
    - Normalizes between 0 and 1
    - Flattens into a 1D state vector
    """
    # Load image (read in grayscale directly)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    
    # Resize
    img = cv2.resize(img, img_size)
    
    # Normalize
    img = img.astype(np.float32) / 255.0
    
    # Flatten
    state = img.flatten()
    
    return state

def get_device():
    """Returns the available device (CUDA or CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
