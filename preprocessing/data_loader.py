"""
Data loading utilities for tomato leaf disease detection dataset.
"""

import os
import numpy as np
from typing import List, Tuple, Dict
import cv2
from sklearn.preprocessing import LabelEncoder

class DataLoader:
    """Handle loading and organizing tomato leaf disease images."""
    
    def __init__(self, data_path: str):
        """
        Initialize data loader.
        
        Args:
            data_path: Path to the data directory
        """
        self.data_path = data_path
        self.label_encoder = LabelEncoder()
        
    def load_dataset(self, subset: str = 'train') -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load images and labels from dataset.
        
        Args:
            subset: 'train' or 'test'
            
        Returns:
            Tuple of (images, labels, class_names)
        """
        subset_path = os.path.join(self.data_path, 'raw', subset)
        
        if not os.path.exists(subset_path):
            raise FileNotFoundError(f"Dataset path not found: {subset_path}")
        
        images = []
        labels = []
        class_names = []
        
        # Get all class directories
        for class_name in sorted(os.listdir(subset_path)):
            class_path = os.path.join(subset_path, class_name)
            
            if not os.path.isdir(class_path):
                continue
                
            class_names.append(class_name)
            
            # Load images from this class
            for image_file in os.listdir(class_path):
                if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_path = os.path.join(class_path, image_file)
                    image = cv2.imread(image_path)
                    
                    if image is not None:
                        images.append(image)
                        labels.append(class_name)
        
        # Convert to numpy arrays
        images = np.array(images)
        labels = self.label_encoder.fit_transform(labels)
        
        return images, labels, class_names
    
    def get_class_distribution(self, labels: np.ndarray) -> Dict[str, int]:
        """Get distribution of classes in the dataset."""
        unique, counts = np.unique(labels, return_counts=True)
        return dict(zip(unique, counts))
