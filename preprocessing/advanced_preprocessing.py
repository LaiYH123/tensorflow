"""
Advanced preprocessing pipeline with image segmentation, enhanced augmentation,
feature selection, and cross-validation improvements
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional
import os
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from config import IMAGE_SIZE
import random

class AdvancedPreprocessing:
    """
    Advanced preprocessing pipeline for tomato leaf disease detection
    """
    
    def __init__(self):
        self.feature_selector = None
        self.scaler = StandardScaler()
        self.selected_features = None
    
    def segment_leaf(self, image: np.ndarray, method='grabcut') -> np.ndarray:
        """
        Automated image segmentation to isolate leaf from background
        
        Args:
            image (np.ndarray): Input RGB image
            method (str): Segmentation method ('grabcut', 'watershed', 'kmeans')
        
        Returns:
            np.ndarray: Segmented image with background removed
        """
        if method == 'grabcut':
            return self._grabcut_segmentation(image)
        elif method == 'watershed':
            return self._watershed_segmentation(image)
        elif method == 'kmeans':
            return self._kmeans_segmentation(image)
        else:
            return image
    
    def _grabcut_segmentation(self, image: np.ndarray) -> np.ndarray:
        """
        GrabCut algorithm for leaf segmentation
        """
        try:
            # Convert to uint8 for OpenCV
            img_uint8 = (image * 255).astype(np.uint8)
            
            # Initialize mask
            mask = np.zeros(img_uint8.shape[:2], np.uint8)
            
            # Define rectangle around the leaf (rough estimation)
            h, w = img_uint8.shape[:2]
            rect = (int(w*0.1), int(h*0.1), int(w*0.8), int(h*0.8))
            
            # Initialize background and foreground models
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            
            # Apply GrabCut
            cv2.grabCut(img_uint8, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            
            # Create final mask
            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
            
            # Apply mask to image
            result = img_uint8 * mask2[:, :, np.newaxis]
            
            return result.astype(np.float32) / 255.0
        
        except Exception:
            # Return original image if segmentation fails
            return image
    
    def _watershed_segmentation(self, image: np.ndarray) -> np.ndarray:
        """
        Watershed algorithm for leaf segmentation
        """
        try:
            # Convert to uint8
            img_uint8 = (image * 255).astype(np.uint8)
            gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
            
            # Noise removal
            kernel = np.ones((3, 3), np.uint8)
            opening = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=2)
            
            # Sure background area
            sure_bg = cv2.dilate(opening, kernel, iterations=3)
            
            # Finding sure foreground area
            dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
            _, sure_fg = cv2.threshold(dist_transform, 0.7*dist_transform.max(), 255, 0)
            
            # Finding unknown region
            sure_fg = np.uint8(sure_fg)
            unknown = cv2.subtract(sure_bg, sure_fg)
            
            # Marker labelling
            _, markers = cv2.connectedComponents(sure_fg)
            markers = markers + 1
            markers[unknown == 255] = 0
            
            # Apply watershed
            markers = cv2.watershed(img_uint8, markers)
            
            # Create mask
            mask = np.where(markers > 1, 1, 0).astype('uint8')
            result = img_uint8 * mask[:, :, np.newaxis]
            
            return result.astype(np.float32) / 255.0
        
        except Exception:
            return image
    
    def _kmeans_segmentation(self, image: np.ndarray) -> np.ndarray:
        """
        K-means clustering for leaf segmentation
        """
        try:
            # Convert to uint8
            img_uint8 = (image * 255).astype(np.uint8)
            
            # Reshape image to 2D array
            pixel_values = img_uint8.reshape((-1, 3))
            pixel_values = np.float32(pixel_values)
            
            # Define criteria and apply kmeans
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
            _, labels, (centers) = cv2.kmeans(pixel_values, 3, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            
            # Convert back to uint8, and make original image
            centers = np.uint8(centers)
            segmented_data = centers[labels.flatten()]
            segmented_image = segmented_data.reshape(img_uint8.shape)
            
            # Create mask based on dominant color (assuming leaf is dominant)
            unique, counts = np.unique(labels, return_counts=True)
            dominant_label = unique[np.argmax(counts)]
            mask = (labels == dominant_label).reshape(img_uint8.shape[:2])
            
            result = img_uint8 * mask[:, :, np.newaxis]
            return result.astype(np.float32) / 255.0
        
        except Exception:
            return image
    
    def advanced_augmentation(self, image: np.ndarray, augment_params: dict = None) -> np.ndarray:
        """
        Enhanced data augmentation with scaling, noise, and more transformations
        
        Args:
            image (np.ndarray): Input image
            augment_params (dict): Augmentation parameters
        
        Returns:
            np.ndarray: Augmented image
        """
        if augment_params is None:
            augment_params = {
                'rotation_range': 30,
                'zoom_range': 0.2,
                'brightness_range': 0.3,
                'noise_factor': 0.1,
                'blur_prob': 0.3,
                'elastic_transform': 0.2
            }
        
        augmented = image.copy()
        
        # Random rotation (enhanced range)
        if random.random() > 0.3:
            angle = random.uniform(-augment_params['rotation_range'], augment_params['rotation_range'])
            h, w = augmented.shape[:2]
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            augmented = cv2.warpAffine(augmented, rotation_matrix, (w, h))
        
        # Random scaling/zooming
        if random.random() > 0.4:
            zoom_factor = random.uniform(1 - augment_params['zoom_range'], 1 + augment_params['zoom_range'])
            h, w = augmented.shape[:2]
            center = (w // 2, h // 2)
            scale_matrix = cv2.getRotationMatrix2D(center, 0, zoom_factor)
            augmented = cv2.warpAffine(augmented, scale_matrix, (w, h))
        
        # Random brightness and contrast
        if random.random() > 0.3:
            brightness_factor = random.uniform(1 - augment_params['brightness_range'], 1 + augment_params['brightness_range'])
            contrast_factor = random.uniform(0.8, 1.2)
            augmented = np.clip(augmented * contrast_factor + brightness_factor - 1, 0, 1)
        
        # Add random noise
        if random.random() > 0.5:
            noise = np.random.normal(0, augment_params['noise_factor'], augmented.shape)
            augmented = np.clip(augmented + noise, 0, 1)
        
        # Random blur
        if random.random() > (1 - augment_params['blur_prob']):
            kernel_size = random.choice([3, 5])
            augmented = cv2.GaussianBlur(augmented, (kernel_size, kernel_size), 0)
        
        # Horizontal flip
        if random.random() > 0.5:
            augmented = cv2.flip(augmented, 1)
        
        # Elastic transformation (simplified)
        if random.random() > (1 - augment_params['elastic_transform']):
            augmented = self._elastic_transform(augmented)
        
        return augmented
    
    def _elastic_transform(self, image: np.ndarray) -> np.ndarray:
        """
        Apply elastic transformation to image
        """
        try:
            h, w = image.shape[:2]
            
            # Create random displacement fields
            dx = np.random.uniform(-10, 10, (h, w)).astype(np.float32)
            dy = np.random.uniform(-10, 10, (h, w)).astype(np.float32)
            
            # Create meshgrid
            x, y = np.meshgrid(np.arange(w), np.arange(h))
            x = x.astype(np.float32)
            y = y.astype(np.float32)
            
            # Apply displacement
            map_x = x + dx
            map_y = y + dy
            
            # Remap the image
            transformed = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
            return transformed
        
        except Exception:
            return image
    
    def feature_selection_mutual_info(self, features: np.ndarray, labels: np.ndarray, 
                                    k_features: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Feature selection using mutual information
        
        Args:
            features (np.ndarray): Feature matrix
            labels (np.ndarray): Target labels
            k_features (int): Number of features to select
        
        Returns:
            tuple: (selected_features, feature_indices)
        """
        print(f"Selecting {k_features} best features using mutual information...")
        
        # Initialize feature selector
        self.feature_selector = SelectKBest(score_func=mutual_info_classif, k=k_features)
        
        # Fit and transform features
        selected_features = self.feature_selector.fit_transform(features, labels)
        
        # Get selected feature indices
        self.selected_features = self.feature_selector.get_support(indices=True)
        
        print(f"Selected {selected_features.shape[1]} features from {features.shape[1]} total features")
        
        return selected_features, self.selected_features
    
    def apply_feature_selection(self, features: np.ndarray) -> np.ndarray:
        """
        Apply previously fitted feature selection to new data
        """
        if self.feature_selector is None:
            print("Warning: Feature selector not fitted. Returning original features.")
            return features
        
        return self.feature_selector.transform(features)
    
    def stratified_cross_validation(self, features: np.ndarray, labels: np.ndarray, 
                                  model, n_splits: int = 5) -> dict:
        """
        Enhanced cross-validation with stratified sampling
        
        Args:
            features (np.ndarray): Feature matrix
            labels (np.ndarray): Target labels
            model: Machine learning model
            n_splits (int): Number of CV folds
        
        Returns:
            dict: Cross-validation results
        """
        print(f"Performing {n_splits}-fold stratified cross-validation...")
        
        # Initialize stratified k-fold
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        # Store results
        cv_scores = []
        fold_details = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(features, labels)):
            print(f"Processing fold {fold + 1}/{n_splits}...")
            
            # Split data
            X_train_fold, X_val_fold = features[train_idx], features[val_idx]
            y_train_fold, y_val_fold = labels[train_idx], labels[val_idx]
            
            # Scale features
            scaler = StandardScaler()
            X_train_fold = scaler.fit_transform(X_train_fold)
            X_val_fold = scaler.transform(X_val_fold)
            
            # Train model
            model_copy = type(model)(**model.get_params())
            model_copy.fit(X_train_fold, y_train_fold)
            
            # Evaluate
            val_score = model_copy.score(X_val_fold, y_val_fold)
            cv_scores.append(val_score)
            
            # Store fold details
            fold_details.append({
                'fold': fold + 1,
                'train_size': len(train_idx),
                'val_size': len(val_idx),
                'val_score': val_score,
                'train_classes': np.bincount(y_train_fold),
                'val_classes': np.bincount(y_val_fold)
            })
        
        results = {
            'cv_scores': cv_scores,
            'mean_score': np.mean(cv_scores),
            'std_score': np.std(cv_scores),
            'fold_details': fold_details
        }
        
        print(f"Cross-validation completed: {results['mean_score']:.4f} ± {results['std_score']:.4f}")
        
        return results
    
    def preprocess_with_segmentation(self, image_path: str, segment_method: str = 'grabcut') -> Optional[np.ndarray]:
        """
        Complete preprocessing pipeline with segmentation
        
        Args:
            image_path (str): Path to image
            segment_method (str): Segmentation method to use
        
        Returns:
            np.ndarray: Preprocessed and segmented image
        """
        try:
            # Load image
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize
            img = cv2.resize(img, IMAGE_SIZE)
            
            # Normalize to [0, 1] range
            img = img.astype(np.float32) / 255.0
            
            # Apply segmentation
            segmented_img = self.segment_leaf(img, method=segment_method)
            
            # Ensure output is in correct format
            if segmented_img is not None:
                # Ensure float32 and [0, 1] range
                segmented_img = segmented_img.astype(np.float32)
                segmented_img = np.clip(segmented_img, 0, 1)
                return segmented_img
            else:
                return img  # Return original if segmentation fails
        
        except Exception as e:
            print(f"Error in advanced preprocessing for {image_path}: {str(e)}")
            # Try basic preprocessing as fallback
            try:
                img = cv2.imread(image_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, IMAGE_SIZE)
                    img = img.astype(np.float32) / 255.0
                    return img
            except:
                pass
            return None
