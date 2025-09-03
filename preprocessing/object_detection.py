"""
Leaf detection using OpenCV for tomato disease detection system.
Detects and segments leaf regions before classification.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)

class LeafDetector:
    """OpenCV-based leaf detection and segmentation."""
    
    def __init__(self, 
                 min_area: int = 1000,
                 max_area: int = 50000,
                 blur_kernel: int = 5,
                 morph_kernel: int = 3):
        """
        Initialize leaf detector.
        
        Args:
            min_area: Minimum contour area for valid leaf
            max_area: Maximum contour area for valid leaf
            blur_kernel: Gaussian blur kernel size
            morph_kernel: Morphological operation kernel size
        """
        self.min_area = min_area
        self.max_area = max_area
        self.blur_kernel = blur_kernel
        self.morph_kernel = morph_kernel
        
        # HSV color ranges for green leaf detection
        self.green_lower = np.array([35, 40, 40])
        self.green_upper = np.array([85, 255, 255])
        
        # Backup color ranges for diseased/yellow leaves
        self.yellow_lower = np.array([20, 100, 100])
        self.yellow_upper = np.array([35, 255, 255])
        
        # Brown/dead leaf ranges
        self.brown_lower = np.array([8, 50, 20])
        self.brown_upper = np.array([20, 200, 200])
    
    def preprocess_for_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better leaf detection.
        
        Args:
            image: Input BGR image
            
        Returns:
            Preprocessed image
        """
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, (self.blur_kernel, self.blur_kernel), 0)
        
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        return hsv
    
    def create_leaf_mask(self, hsv_image: np.ndarray) -> np.ndarray:
        """
        Create binary mask for leaf regions using color segmentation.
        
        Args:
            hsv_image: HSV image
            
        Returns:
            Binary mask of leaf regions
        """
        # Create masks for different leaf colors
        green_mask = cv2.inRange(hsv_image, self.green_lower, self.green_upper)
        yellow_mask = cv2.inRange(hsv_image, self.yellow_lower, self.yellow_upper)
        brown_mask = cv2.inRange(hsv_image, self.brown_lower, self.brown_upper)
        
        # Combine all masks
        combined_mask = cv2.bitwise_or(green_mask, yellow_mask)
        combined_mask = cv2.bitwise_or(combined_mask, brown_mask)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((self.morph_kernel, self.morph_kernel), np.uint8)
        
        # Remove noise
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # Fill holes
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        
        # Dilate to ensure leaf edges are captured
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)
        
        return combined_mask
    
    def find_leaf_contours(self, mask: np.ndarray) -> List[np.ndarray]:
        """
        Find leaf contours from binary mask.
        
        Args:
            mask: Binary mask image
            
        Returns:
            List of valid leaf contours
        """
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_area <= area <= self.max_area:
                # Additional shape filtering
                if self._is_leaf_shaped(contour):
                    valid_contours.append(contour)
        
        # Sort by area (largest first)
        valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)
        
        return valid_contours
    
    def _is_leaf_shaped(self, contour: np.ndarray) -> bool:
        """
        Check if contour has leaf-like characteristics.
        
        Args:
            contour: Contour to analyze
            
        Returns:
            True if contour is leaf-shaped
        """
        # Calculate aspect ratio
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h
        
        # Leaves typically have aspect ratio between 0.3 and 3.0
        if not (0.3 <= aspect_ratio <= 3.0):
            return False
        
        # Calculate extent (contour area vs bounding box area)
        contour_area = cv2.contourArea(contour)
        bbox_area = w * h
        extent = float(contour_area) / bbox_area
        
        # Leaves typically have extent between 0.3 and 0.9
        if not (0.3 <= extent <= 0.9):
            return False
        
        # Calculate solidity (contour area vs convex hull area)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solidity = float(contour_area) / hull_area
            # Leaves typically have solidity between 0.7 and 1.0
            if not (0.7 <= solidity <= 1.0):
                return False
        
        return True
    
    def get_bounding_boxes(self, contours: List[np.ndarray]) -> List[Tuple[int, int, int, int]]:
        """
        Get bounding boxes for leaf contours.
        
        Args:
            contours: List of leaf contours
            
        Returns:
            List of bounding boxes as (x, y, width, height)
        """
        bounding_boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            bounding_boxes.append((x, y, w, h))
        
        return bounding_boxes
    
    def detect_leaves(self, image: np.ndarray, 
                     max_leaves: int = 5) -> Dict[str, any]:
        """
        Complete leaf detection pipeline.
        
        Args:
            image: Input BGR image
            max_leaves: Maximum number of leaves to detect
            
        Returns:
            Dictionary containing detection results
        """
        try:
            original_image = image.copy()
            
            # Preprocess image
            hsv_image = self.preprocess_for_detection(image)
            
            # Create leaf mask
            leaf_mask = self.create_leaf_mask(hsv_image)
            
            # Find contours
            contours = self.find_leaf_contours(leaf_mask)
            
            # Limit number of detected leaves
            if len(contours) > max_leaves:
                contours = contours[:max_leaves]
            
            # Get bounding boxes
            bounding_boxes = self.get_bounding_boxes(contours)
            
            # Extract leaf regions
            leaf_regions = []
            for bbox in bounding_boxes:
                x, y, w, h = bbox
                # Add padding to ensure complete leaf capture
                padding = 10
                x_pad = max(0, x - padding)
                y_pad = max(0, y - padding)
                w_pad = min(image.shape[1] - x_pad, w + 2 * padding)
                h_pad = min(image.shape[0] - y_pad, h + 2 * padding)
                
                leaf_region = original_image[y_pad:y_pad + h_pad, x_pad:x_pad + w_pad]
                leaf_regions.append(leaf_region)
            
            detection_results = {
                'original_image': original_image,
                'mask': leaf_mask,
                'contours': contours,
                'bounding_boxes': bounding_boxes,
                'leaf_regions': leaf_regions,
                'num_leaves_detected': len(contours)
            }
            
            logger.info(f"Detected {len(contours)} leaf regions")
            return detection_results
            
        except Exception as e:
            logger.error(f"Error in leaf detection: {str(e)}")
            # Return original image as fallback
            return {
                'original_image': image,
                'mask': np.zeros(image.shape[:2], dtype=np.uint8),
                'contours': [],
                'bounding_boxes': [(0, 0, image.shape[1], image.shape[0])],
                'leaf_regions': [image],
                'num_leaves_detected': 1
            }
    
    def visualize_detection(self, detection_results: Dict[str, any]) -> np.ndarray:
        """
        Visualize leaf detection results with bounding boxes.
        
        Args:
            detection_results: Results from detect_leaves()
            
        Returns:
            Annotated image with bounding boxes
        """
        annotated_image = detection_results['original_image'].copy()
        bounding_boxes = detection_results['bounding_boxes']
        
        # Draw bounding boxes
        for i, (x, y, w, h) in enumerate(bounding_boxes):
            # Draw rectangle
            cv2.rectangle(annotated_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Add label
            label = f"Leaf {i + 1}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(annotated_image, (x, y - label_size[1] - 10), 
                         (x + label_size[0], y), (0, 255, 0), -1)
            cv2.putText(annotated_image, label, (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Add detection count
        count_text = f"Leaves Detected: {detection_results['num_leaves_detected']}"
        cv2.putText(annotated_image, count_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return annotated_image
    
    def extract_largest_leaf(self, detection_results: Dict[str, any]) -> np.ndarray:
        """
        Extract the largest detected leaf region for classification.
        
        Args:
            detection_results: Results from detect_leaves()
            
        Returns:
            Largest leaf region image
        """
        leaf_regions = detection_results['leaf_regions']
        
        if not leaf_regions:
            return detection_results['original_image']
        
        # Return the first (largest) leaf region
        return leaf_regions[0]
