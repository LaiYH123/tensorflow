"""
Image preprocessing module for tomato leaf disease detection
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import os
from config import IMAGE_SIZE

def preprocess_image(image_path: str, target_size: Tuple[int, int] = IMAGE_SIZE) -> Optional[np.ndarray]:
    """
    Preprocess a single image: load, resize, and normalize
    
    Args:
        image_path (str): Path to the image file
        target_size (tuple): Target image size (width, height)
    
    Returns:
        np.ndarray: Preprocessed image array or None if error
    """
    try:
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not load image {image_path}")
            return None
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to standard size
        img = cv2.resize(img, target_size)
        
        # Normalize pixels to 0-1 range
        img = img.astype(np.float32) / 255.0
        
        return img
    
    except Exception as e:
        print(f"Error preprocessing image {image_path}: {str(e)}")
        return None

def augment_image(image: np.ndarray) -> np.ndarray:
    """
    Apply data augmentation to an image
    
    Args:
        image (np.ndarray): Input image
    
    Returns:
        np.ndarray: Augmented image
    """
    # Random horizontal flip
    if np.random.random() > 0.5:
        image = cv2.flip(image, 1)
    
    # Random rotation (-15 to +15 degrees)
    angle = np.random.uniform(-15, 15)
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    image = cv2.warpAffine(image, rotation_matrix, (w, h))
    
    # Random brightness adjustment
    brightness_factor = np.random.uniform(0.8, 1.2)
    image = np.clip(image * brightness_factor, 0, 1)
    
    return image

def load_images_from_folder(folder_path: str, max_images: int = None) -> Tuple[list, list]:
    """
    Load all images from a folder and return them with labels
    
    Args:
        folder_path (str): Path to the folder containing class subfolders
        max_images (int): Maximum number of images to load per class
    
    Returns:
        tuple: (images, labels) lists
    """
    images = []
    labels = []
    
    if not os.path.exists(folder_path):
        print(f"Error: Folder {folder_path} does not exist")
        return images, labels
    
    class_folders = [f for f in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, f))]
    
    for class_name in class_folders:
        class_path = os.path.join(folder_path, class_name)
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if max_images:
            image_files = image_files[:max_images]
        
        print(f"Loading {len(image_files)} images from {class_name}...")
        
        for image_file in image_files:
            image_path = os.path.join(class_path, image_file)
            preprocessed_image = preprocess_image(image_path)
            
            if preprocessed_image is not None:
                images.append(preprocessed_image)
                labels.append(class_name)
    
    return images, labels

def validate_image_format(image_path: str) -> bool:
    """
    Validate if the image file is in correct format
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        bool: True if valid, False otherwise
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return False
        
        # Check if image has proper dimensions
        if len(img.shape) != 3 or img.shape[2] != 3:
            return False
        
        return True
    
    except Exception:
        return False
