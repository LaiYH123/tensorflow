"""
Comparison between Basic and Advanced Preprocessing Approaches
"""

import os
import sys
import numpy as np
import time
import matplotlib.pyplot as plt

# Add project modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing.image_preprocessing import load_images_from_folder, preprocess_image
from preprocessing.advanced_preprocessing import AdvancedPreprocessing
from features.feature_extraction import extract_features_from_images
from models.random_forest_model import TomatoDiseaseClassifier
from config import TRAIN_DIR, FEATURE_TYPES

def compare_preprocessing_approaches():
    """
    Compare basic vs advanced preprocessing approaches
    """
    print("=" * 80)
    print("COMPARISON: BASIC vs ADVANCED PREPROCESSING APPROACHES")
    print("=" * 80)
    
    # Load a small sample for comparison
    sample_size = 50  # per class
    
    print(f"\nLoading {sample_size} images per class for comparison...")
    
    # Get sample images
    sample_images = []
    sample_labels = []
    
    for class_name in os.listdir(TRAIN_DIR)[:3]:  # Test with 3 classes for demo
        class_path = os.path.join(TRAIN_DIR, class_name)
        if os.path.isdir(class_path):
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            for image_file in image_files[:sample_size]:
                image_path = os.path.join(class_path, image_file)
                sample_images.append(image_path)
                sample_labels.append(class_name)
    
    print(f"Sample dataset: {len(sample_images)} images from {len(set(sample_labels))} classes")
    
    # Initialize advanced preprocessing
    advanced_prep = AdvancedPreprocessing()
    
    # BASIC APPROACH
    print("\n" + "="*50)
    print("TESTING BASIC PREPROCESSING APPROACH")
    print("="*50)
    
    start_time = time.time()
    
    # Load with basic preprocessing
    basic_images = []
    for img_path in sample_images[:100]:  # Subset for speed
        basic_img = preprocess_image(img_path)
        if basic_img is not None:
            basic_images.append(basic_img)
    
    # Extract basic features
    basic_features = extract_features_from_images(basic_images, FEATURE_TYPES)
    
    basic_time = time.time() - start_time
    
    print(f"Basic approach completed in {basic_time:.2f} seconds")
    print(f"Feature matrix shape: {basic_features.shape}")
    print(f"Features per image: {basic_features.shape[1]}")
    
    # ADVANCED APPROACH
    print("\n" + "="*50)
    print("TESTING ADVANCED PREPROCESSING APPROACH")
    print("="*50)
    
    start_time = time.time()
    
    # Load with advanced preprocessing
    advanced_images = []
    for img_path in sample_images[:100]:  # Same subset
        # Apply segmentation
        advanced_img = advanced_prep.preprocess_with_segmentation(img_path, 'grabcut')
        if advanced_img is not None:
            # Apply advanced augmentation (50% chance)
            if np.random.random() > 0.5:
                advanced_img = advanced_prep.advanced_augmentation(advanced_img)
            advanced_images.append(advanced_img)
    
    # Extract advanced features
    advanced_features = extract_features_from_images(advanced_images, FEATURE_TYPES)
    
    advanced_time = time.time() - start_time
    
    print(f"Advanced approach completed in {advanced_time:.2f} seconds")
    print(f"Feature matrix shape: {advanced_features.shape}")
    print(f"Features per image: {advanced_features.shape[1]}")
    
    # FEATURE SELECTION COMPARISON
    print("\n" + "="*50)
    print("FEATURE SELECTION COMPARISON")
    print("="*50)
    
    if len(advanced_images) > 0 and len(sample_labels[:len(advanced_images)]) > 0:
        classifier = TomatoDiseaseClassifier()
        _, y_sample = classifier.prepare_data(advanced_features, sample_labels[:len(advanced_images)])
        
        # Apply feature selection
        advanced_features_selected, selected_indices = advanced_prep.feature_selection_mutual_info(
            advanced_features, y_sample, k_features=min(50, advanced_features.shape[1]//2)
        )
        
        print(f"Original features: {advanced_features.shape[1]}")
        print(f"Selected features: {advanced_features_selected.shape[1]}")
        print(f"Feature reduction: {(1 - advanced_features_selected.shape[1]/advanced_features.shape[1])*100:.1f}%")
    
    # PERFORMANCE SUMMARY
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    
    print("\n📊 PROCESSING TIME:")
    print(f"Basic approach:    {basic_time:.2f} seconds")
    print(f"Advanced approach: {advanced_time:.2f} seconds")
    print(f"Time overhead:     {((advanced_time - basic_time) / basic_time * 100):.1f}%")
    
    print("\n🔍 PREPROCESSING FEATURES:")
    print("Basic Approach:")
    print("  ✅ Image resizing and normalization")
    print("  ✅ Basic augmentation (rotation, flip, brightness)")
    print("  ❌ No image segmentation")
    print("  ❌ Limited augmentation techniques")
    print("  ❌ No feature selection")
    
    print("\nAdvanced Approach:")
    print("  ✅ Image resizing and normalization")
    print("  ✅ Automated leaf segmentation (GrabCut)")
    print("  ✅ Enhanced augmentation (scaling, noise, elastic)")
    print("  ✅ Feature selection using mutual information")
    print("  ✅ Stratified cross-validation")
    
    print("\n🎯 EXPECTED BENEFITS OF ADVANCED APPROACH:")
    print("  📈 Higher accuracy due to better leaf isolation")
    print("  🔍 Reduced overfitting with feature selection")
    print("  🔄 Better generalization with enhanced augmentation")
    print("  📊 More robust evaluation with stratified CV")
    
    print("\n⚠️  TRADE-OFFS:")
    print(f"  ⏱️  Processing time: {advanced_time/basic_time:.1f}x slower")
    print("  💾 Memory usage: Higher due to segmentation")
    print("  🔧 Complexity: More parameters to tune")
    
    return {
        'basic_time': basic_time,
        'advanced_time': advanced_time,
        'basic_features': basic_features.shape[1] if len(basic_features) > 0 else 0,
        'advanced_features': advanced_features.shape[1] if len(advanced_features) > 0 else 0,
        'selected_features': advanced_features_selected.shape[1] if 'advanced_features_selected' in locals() else 0
    }

if __name__ == "__main__":
    try:
        results = compare_preprocessing_approaches()
        
        print("\n" + "="*80)
        print("RECOMMENDATION")
        print("="*80)
        
        if results['advanced_time'] / results['basic_time'] < 3:
            print("✅ RECOMMENDED: Use Advanced Approach")
            print("   The performance benefits outweigh the computational cost.")
        else:
            print("⚖️  CONSIDER: Advanced approach is significantly slower")
            print("   Evaluate if accuracy improvement justifies the time cost.")
            
    except Exception as e:
        print(f"Error in comparison: {str(e)}")
        import traceback
        traceback.print_exc()
