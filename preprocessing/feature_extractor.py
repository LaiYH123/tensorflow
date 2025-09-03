"""
Feature extraction for tomato leaf disease detection.
Extracts color, texture, and statistical features from leaf regions.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple
from skimage.feature import local_binary_pattern
from scipy import stats
import logging

logger = logging.getLogger(__name__)

class FeatureExtractor:
    """Extract features from preprocessed leaf images."""
    
    def __init__(self, 
                 color_bins: int = 32,
                 lbp_radius: int = 3,
                 lbp_n_points: int = 24):
        """
        Initialize feature extractor.
        
        Args:
            color_bins: Number of bins for color histograms
            lbp_radius: Radius for Local Binary Pattern
            lbp_n_points: Number of points for LBP
        """
        self.color_bins = color_bins
        self.lbp_radius = lbp_radius
        self.lbp_n_points = lbp_n_points
    
    def extract_color_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract color-based features from image.
        
        Args:
            image: Preprocessed image (0-1 range)
            
        Returns:
            Color feature vector
        """
        # Convert to proper range for OpenCV
        img_uint8 = (image * 255).astype(np.uint8)
        
        # RGB histograms
        rgb_features = []
        for i in range(3):  # R, G, B channels
            hist = cv2.calcHist([img_uint8], [i], None, [self.color_bins], [0, 256])
            hist = hist.flatten() / hist.sum()  # Normalize
            rgb_features.extend(hist)
        
        # HSV histograms
        hsv_img = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
        hsv_features = []
        for i in range(3):  # H, S, V channels
            if i == 0:  # Hue channel
                hist = cv2.calcHist([hsv_img], [i], None, [self.color_bins], [0, 180])
            else:  # Saturation and Value channels
                hist = cv2.calcHist([hsv_img], [i], None, [self.color_bins], [0, 256])
            hist = hist.flatten() / hist.sum()  # Normalize
            hsv_features.extend(hist)
        
        # Color moments (mean, std, skewness) for each channel
        color_moments = []
        for channel in cv2.split(img_uint8):
            channel_flat = channel.flatten()
            moments = [
                np.mean(channel_flat),
                np.std(channel_flat),
                stats.skew(channel_flat)
            ]
            color_moments.extend(moments)
        
        # Combine all color features
        color_features = np.concatenate([rgb_features, hsv_features, color_moments])
        
        return color_features
    
    def extract_texture_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract texture features using Local Binary Pattern.
        
        Args:
            image: Preprocessed image (0-1 range)
            
        Returns:
            Texture feature vector
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)
        
        # Compute Local Binary Pattern
        lbp = local_binary_pattern(gray, self.lbp_n_points, self.lbp_radius, method='uniform')
        
        # Calculate LBP histogram
        n_bins = self.lbp_n_points + 2
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
        lbp_hist = lbp_hist.astype(float)
        lbp_hist /= (lbp_hist.sum() + 1e-7)  # Normalize
        
        # Additional texture measures
        texture_measures = []
        
        # Gray-Level Co-occurrence Matrix features (simplified)
        # Calculate contrast, dissimilarity, homogeneity
        gray_com = gray.astype(np.float32)
        
        # Contrast (measure of local variations)
        laplacian = cv2.Laplacian(gray_com, cv2.CV_64F)
        contrast = np.var(laplacian)
        
        # Energy (measure of uniformity)
        energy = np.sum(gray_com ** 2) / (gray_com.size)
        
        # Entropy (measure of randomness)
        hist, _ = np.histogram(gray, bins=256, range=(0, 256))
        hist = hist.astype(float) / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-7))
        
        texture_measures.extend([contrast, energy, entropy])
        
        # Combine LBP histogram with texture measures
        texture_features = np.concatenate([lbp_hist, texture_measures])
        
        return texture_features
    
    def extract_statistical_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from image.
        
        Args:
            image: Preprocessed image (0-1 range)
            
        Returns:
            Statistical feature vector
        """
        img_uint8 = (image * 255).astype(np.uint8)
        statistical_features = []
        
        # Per-channel statistics
        for channel in cv2.split(img_uint8):
            channel_flat = channel.flatten().astype(float)
            
            # Basic statistics
            stats_features = [
                np.mean(channel_flat),      # Mean
                np.std(channel_flat),       # Standard deviation
                np.var(channel_flat),       # Variance
                stats.skew(channel_flat),   # Skewness
                stats.kurtosis(channel_flat), # Kurtosis
                np.min(channel_flat),       # Minimum
                np.max(channel_flat),       # Maximum
                np.median(channel_flat),    # Median
                np.percentile(channel_flat, 25),  # 25th percentile
                np.percentile(channel_flat, 75),  # 75th percentile
            ]
            statistical_features.extend(stats_features)
        
        # Overall image statistics
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY).flatten().astype(float)
        overall_stats = [
            np.mean(gray),
            np.std(gray),
            stats.skew(gray),
            stats.kurtosis(gray),
        ]
        statistical_features.extend(overall_stats)
        
        return np.array(statistical_features)
    
    def extract_shape_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract basic shape features from image.
        
        Args:
            image: Preprocessed image (0-1 range)
            
        Returns:
            Shape feature vector
        """
        img_uint8 = (image * 255).astype(np.uint8)
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        
        # Find contours for shape analysis
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        shape_features = []
        
        if contours:
            # Use the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Basic shape measurements
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            # Aspect ratio
            x, y, w, h = cv2.boundingRect(largest_contour)
            aspect_ratio = float(w) / h if h > 0 else 0
            
            # Extent (contour area vs bounding rectangle area)
            rect_area = w * h
            extent = float(area) / rect_area if rect_area > 0 else 0
            
            # Solidity (contour area vs convex hull area)
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            
            # Compactness
            compactness = (perimeter ** 2) / area if area > 0 else 0
            
            shape_features = [area, perimeter, aspect_ratio, extent, solidity, compactness]
        else:
            # Default values if no contours found
            shape_features = [0, 0, 1, 0, 0, 0]
        
        return np.array(shape_features)
    
    def extract_features(self, image: np.ndarray, 
                        feature_types: List[str] = ['color', 'texture', 'statistical']) -> np.ndarray:
        """
        Extract comprehensive features from single image.
        
        Args:
            image: Preprocessed image (0-1 range)
            feature_types: Types of features to extract
            
        Returns:
            Combined feature vector
        """
        try:
            features = []
            
            if 'color' in feature_types:
                color_features = self.extract_color_features(image)
                features.append(color_features)
            
            if 'texture' in feature_types:
                texture_features = self.extract_texture_features(image)
                features.append(texture_features)
            
            if 'statistical' in feature_types:
                statistical_features = self.extract_statistical_features(image)
                features.append(statistical_features)
            
            if 'shape' in feature_types:
                shape_features = self.extract_shape_features(image)
                features.append(shape_features)
            
            # Combine all features
            combined_features = np.concatenate(features) if features else np.array([])
            
            return combined_features
            
        except Exception as e:
            logger.error(f"Error extracting features: {str(e)}")
            # Return zeros as fallback
            return np.zeros(self._get_feature_dimension(feature_types))
    
    def extract_batch_features(self, images: np.ndarray, 
                             feature_types: List[str] = ['color', 'texture', 'statistical']) -> np.ndarray:
        """
        Extract features from batch of images.
        
        Args:
            images: Batch of preprocessed images
            feature_types: Types of features to extract
            
        Returns:
            Feature matrix (n_samples, n_features)
        """
        batch_features = []
        
        for image in images:
            features = self.extract_features(image, feature_types)
            batch_features.append(features)
        
        return np.array(batch_features)
    
    def _get_feature_dimension(self, feature_types: List[str]) -> int:
        """Get the expected feature dimension based on feature types."""
        dim = 0
        if 'color' in feature_types:
            dim += self.color_bins * 6 + 9  # RGB + HSV histograms + color moments
        if 'texture' in feature_types:
            dim += self.lbp_n_points + 2 + 3  # LBP histogram + texture measures
        if 'statistical' in feature_types:
            dim += 30 + 4  # Per-channel stats + overall stats
        if 'shape' in feature_types:
            dim += 6  # Shape features
        return dim
