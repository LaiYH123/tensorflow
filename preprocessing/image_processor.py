"""
Image preprocessing utilities for tomato leaf disease detection.
"""

import cv2
import numpy as np
from typing import Tuple, Optional

class ImageProcessor:
    """Handle image preprocessing operations."""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize image processor.
        
        Args:
            target_size: Target size for resizing images (height, width)
        """
        self.target_size = target_size
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess a single image.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed image
        """
        # Resize image
        processed = cv2.resize(image, self.target_size)
        
        # Normalize to [0, 1]
        processed = processed.astype(np.float32) / 255.0
        
        return processed
    
    def preprocess_batch(self, images: np.ndarray) -> np.ndarray:
        """
        Preprocess a batch of images.
        
        Args:
            images: Batch of images
            
        Returns:
            Preprocessed images
        """
        processed_images = []
        
        for image in images:
            processed = self.preprocess_image(image)
            processed_images.append(processed)
        
        return np.array(processed_images)
    
    def augment_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation to image.
        
        Args:
            image: Input image
            
        Returns:
            Augmented image
        """
        # Random rotation (±15 degrees)
        angle = np.random.uniform(-15, 15)
        center = (image.shape[1] // 2, image.shape[0] // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, rotation_matrix, (image.shape[1], image.shape[0]))
        
        # Random horizontal flip
        if np.random.random() > 0.5:
            rotated = cv2.flip(rotated, 1)
        
        # Random brightness adjustment
        brightness_factor = np.random.uniform(0.8, 1.2)
        brightened = cv2.convertScaleAbs(rotated, alpha=brightness_factor)
        
        return brightened
