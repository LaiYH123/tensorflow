"""
Feature extraction module for tomato leaf disease detection
"""

import cv2
import numpy as np
from typing import List, Dict
from skimage.feature import local_binary_pattern
from config import COLOR_BINS, LBP_RADIUS, LBP_N_POINTS

def extract_color_features(image: np.ndarray) -> np.ndarray:
    """
    Extract color features from RGB and HSV histograms
    
    Args:
        image (np.ndarray): Preprocessed RGB image
    
    Returns:
        np.ndarray: Color feature vector
    """
    # Ensure image is in correct format and range
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    
    # Ensure values are in [0, 1] range
    image = np.clip(image, 0, 1)
    
    # Convert to uint8 for OpenCV operations
    image_uint8 = (image * 255).astype(np.uint8)
    
    # Convert to HSV for better color analysis
    hsv_image = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2HSV)
    
    # RGB histograms
    rgb_features = []
    for channel in range(3):
        # Use uint8 image for histogram calculation
        channel_data = image_uint8[:,:,channel]
        hist = cv2.calcHist([channel_data], [0], None, [COLOR_BINS], [0, 256])
        rgb_features.extend(hist.flatten())
    
    # HSV histograms
    hsv_features = []
    for channel in range(3):
        hist = cv2.calcHist([hsv_image[:,:,channel]], [0], None, [COLOR_BINS], [0, 256])
        hsv_features.extend(hist.flatten())
    
    return np.array(rgb_features + hsv_features)

def extract_texture_features(image: np.ndarray) -> np.ndarray:
    """
    Extract texture features using Local Binary Patterns (LBP)
    
    Args:
        image (np.ndarray): Preprocessed RGB image
    
    Returns:
        np.ndarray: Texture feature vector
    """
    # Ensure image is in correct format
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    
    # Ensure values are in [0, 1] range
    image = np.clip(image, 0, 1)
    
    # Convert to uint8 and then to grayscale
    image_uint8 = (image * 255).astype(np.uint8)
    gray_image = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2GRAY)
    
    # Apply Local Binary Pattern
    lbp = local_binary_pattern(gray_image, LBP_N_POINTS, LBP_RADIUS, method='uniform')
    
    # Calculate LBP histogram
    n_bins = LBP_N_POINTS + 2
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    
    # Normalize histogram
    lbp_hist = lbp_hist.astype(float)
    lbp_hist /= (lbp_hist.sum() + 1e-7)
    
    return lbp_hist

def extract_statistical_features(image: np.ndarray) -> np.ndarray:
    """
    Extract statistical features from image
    
    Args:
        image (np.ndarray): Preprocessed RGB image
    
    Returns:
        np.ndarray: Statistical feature vector
    """
    # Ensure image is in correct format
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    
    # Ensure values are in [0, 1] range
    image = np.clip(image, 0, 1)
    
    features = []
    
    # For each color channel
    for channel in range(3):
        channel_data = image[:,:,channel]
        
        # Basic statistics
        features.extend([
            np.mean(channel_data),      # Mean
            np.std(channel_data),       # Standard deviation
            np.var(channel_data),       # Variance
            np.min(channel_data),       # Minimum
            np.max(channel_data),       # Maximum
            np.median(channel_data),    # Median
        ])
        
        # Higher order moments
        features.extend([
            np.percentile(channel_data, 25),    # 25th percentile
            np.percentile(channel_data, 75),    # 75th percentile
        ])
    
    # Overall image statistics
    image_uint8 = (image * 255).astype(np.uint8)
    gray_image = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2GRAY)
    features.extend([
        np.mean(gray_image),
        np.std(gray_image),
        np.var(gray_image)
    ])
    
    return np.array(features)

def extract_all_features(image: np.ndarray, feature_types: List[str] = None) -> Dict[str, np.ndarray]:
    """
    Extract all types of features from an image
    
    Args:
        image (np.ndarray): Preprocessed RGB image
        feature_types (list): Types of features to extract
    
    Returns:
        dict: Dictionary containing different feature types
    """
    if feature_types is None:
        feature_types = ['color', 'texture', 'statistical']
    
    features = {}
    
    if 'color' in feature_types:
        features['color'] = extract_color_features(image)
    
    if 'texture' in feature_types:
        features['texture'] = extract_texture_features(image)
    
    if 'statistical' in feature_types:
        features['statistical'] = extract_statistical_features(image)
    
    return features

def combine_features(feature_dict: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Combine different feature types into a single feature vector
    
    Args:
        feature_dict (dict): Dictionary of feature arrays
    
    Returns:
        np.ndarray: Combined feature vector
    """
    combined = []
    
    for feature_type, feature_array in feature_dict.items():
        combined.extend(feature_array.flatten())
    
    return np.array(combined)

def extract_features_from_images(images: List[np.ndarray], feature_types: List[str] = None) -> np.ndarray:
    """
    Extract features from a list of images
    
    Args:
        images (list): List of preprocessed images
        feature_types (list): Types of features to extract
    
    Returns:
        np.ndarray: Feature matrix (n_samples, n_features)
    """
    all_features = []
    
    print(f"Extracting features from {len(images)} images...")
    
    for i, image in enumerate(images):
        if i % 100 == 0:
            print(f"Processing image {i+1}/{len(images)}")
        
        # Extract all feature types
        feature_dict = extract_all_features(image, feature_types)
        
        # Combine into single vector
        combined_features = combine_features(feature_dict)
        all_features.append(combined_features)
    
    return np.array(all_features)
