"""
Simple Usage Guide for Advanced Preprocessing with Random Forest

This script shows the basic usage of advanced preprocessing features
while keeping Random Forest as the only machine learning algorithm.
"""

import os
import numpy as np
from preprocessing.advanced_preprocessing import AdvancedPreprocessing
from features.feature_extraction import TomatoFeatureExtractor
from models.random_forest_model import TomatoDiseaseClassifier
from config import DATASET_DIR

def simple_advanced_usage():
    """
    Simple example of how to use advanced preprocessing
    """
    print("Simple Advanced Preprocessing Usage")
    print("="*50)
    
    # 1. Initialize advanced preprocessing
    advanced_preprocessor = AdvancedPreprocessing()
    feature_extractor = TomatoFeatureExtractor()
    
    # 2. Get a sample image
    train_dir = os.path.join(DATASET_DIR, 'train')
    disease_classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    
    if not disease_classes:
        print("No disease classes found in dataset!")
        return
    
    sample_class = disease_classes[0]
    sample_class_path = os.path.join(train_dir, sample_class)
    image_files = [f for f in os.listdir(sample_class_path) if f.endswith(('.jpg', '.JPG'))]
    
    if not image_files:
        print("No images found!")
        return
    
    sample_image_path = os.path.join(sample_class_path, image_files[0])
    print(f"Processing sample image: {sample_image_path}")
    
    # 3. Apply advanced preprocessing with segmentation
    print("\nStep 1: Applying segmentation...")
    
    # Option A: GrabCut segmentation (recommended for leaves)
    segmented_img_grabcut = advanced_preprocessor.preprocess_with_segmentation(
        sample_image_path, 
        segment_method='grabcut'
    )
    
    # Option B: Watershed segmentation
    segmented_img_watershed = advanced_preprocessor.preprocess_with_segmentation(
        sample_image_path, 
        segment_method='watershed'
    )
    
    # Option C: K-means segmentation
    segmented_img_kmeans = advanced_preprocessor.preprocess_with_segmentation(
        sample_image_path, 
        segment_method='kmeans'
    )
    
    if segmented_img_grabcut is not None:
        print("✓ GrabCut segmentation successful")
    if segmented_img_watershed is not None:
        print("✓ Watershed segmentation successful")
    if segmented_img_kmeans is not None:
        print("✓ K-means segmentation successful")
    
    # 4. Apply advanced augmentation
    print("\nStep 2: Applying advanced augmentation...")
    
    if segmented_img_grabcut is not None:
        # Custom augmentation parameters
        augment_params = {
            'rotation_range': 30,      # Rotate up to 30 degrees
            'zoom_range': 0.2,         # Zoom in/out by 20%
            'brightness_range': 0.3,   # Adjust brightness by 30%
            'noise_factor': 0.1,       # Add 10% noise
            'blur_prob': 0.3,          # 30% chance to blur
            'elastic_transform': 0.2   # 20% chance for elastic transform
        }
        
        augmented_img = advanced_preprocessor.advanced_augmentation(
            segmented_img_grabcut,
            augment_params=augment_params
        )
        
        print("✓ Advanced augmentation applied")
    
    # 5. Extract features from processed image
    print("\nStep 3: Extracting features...")
    
    if segmented_img_grabcut is not None:
        features = feature_extractor.extract_all_features(segmented_img_grabcut)
        print(f"✓ Extracted {len(features)} features")
        
        # Show feature breakdown
        color_features = feature_extractor.extract_color_features(segmented_img_grabcut)
        texture_features = feature_extractor.extract_texture_features(segmented_img_grabcut)
        stat_features = feature_extractor.extract_statistical_features(segmented_img_grabcut)
        
        print(f"  - Color features: {len(color_features)}")
        print(f"  - Texture features: {len(texture_features)}")
        print(f"  - Statistical features: {len(stat_features)}")
    
    # 6. Demonstrate feature selection
    print("\nStep 4: Feature selection example...")
    
    # For demonstration, create dummy data
    dummy_features = np.random.rand(100, len(features))  # 100 samples
    dummy_labels = np.random.randint(0, 3, 100)  # 3 classes
    
    # Apply feature selection
    selected_features, selected_indices = advanced_preprocessor.feature_selection_mutual_info(
        dummy_features, 
        dummy_labels, 
        k_features=50  # Select top 50 features
    )
    
    print(f"✓ Selected {selected_features.shape[1]} best features")
    
    # 7. Train Random Forest with selected features
    print("\nStep 5: Training Random Forest...")
    
    classifier = TomatoDiseaseClassifier(n_trees=100)
    
    # Prepare dummy labels for training
    dummy_string_labels = [f'disease_{i%3}' for i in dummy_labels]
    
    # Prepare data (this would normally be your full dataset)
    X_processed, y_encoded = classifier.prepare_data(selected_features, dummy_string_labels)
    
    # Train the model
    classifier.train(X_processed, y_encoded)
    print("✓ Random Forest trained successfully")
    
    # 8. Cross-validation example
    print("\nStep 6: Cross-validation...")
    
    from sklearn.ensemble import RandomForestClassifier
    rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
    
    cv_results = advanced_preprocessor.stratified_cross_validation(
        selected_features, 
        dummy_labels, 
        rf_model, 
        n_splits=3
    )
    
    print(f"✓ CV Score: {cv_results['mean_score']:.4f} ± {cv_results['std_score']:.4f}")
    
    print("\n" + "="*50)
    print("ADVANCED PREPROCESSING FEATURES SUMMARY")
    print("="*50)
    print("Available segmentation methods:")
    print("  • grabcut    - Best for leaf isolation")
    print("  • watershed  - Good for complex backgrounds")
    print("  • kmeans     - Fast clustering-based segmentation")
    print()
    print("Advanced augmentation features:")
    print("  • Enhanced rotation (custom range)")
    print("  • Zoom/scaling transformations")
    print("  • Brightness and contrast adjustment")
    print("  • Random noise injection")
    print("  • Gaussian blur")
    print("  • Elastic transformations")
    print()
    print("Feature selection:")
    print("  • Mutual information-based selection")
    print("  • Automatic feature ranking")
    print("  • Configurable number of features")
    print()
    print("Enhanced cross-validation:")
    print("  • Stratified sampling")
    print("  • Detailed fold analysis")
    print("  • Feature scaling integration")
    print()
    print("All features work with Random Forest algorithm only!")

def quick_preprocessing_example():
    """
    Quick example for immediate use
    """
    print("\nQUICK EXAMPLE - Process one image")
    print("="*40)
    
    # Initialize
    advanced_preprocessor = AdvancedPreprocessing()
    
    # Path to your image
    train_dir = os.path.join(DATASET_DIR, 'train')
    disease_classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    
    if disease_classes:
        sample_path = os.path.join(train_dir, disease_classes[0])
        image_files = [f for f in os.listdir(sample_path) if f.endswith('.jpg')]
        
        if image_files:
            image_path = os.path.join(sample_path, image_files[0])
            
            # One-line advanced preprocessing
            processed_image = advanced_preprocessor.preprocess_with_segmentation(
                image_path, 
                segment_method='grabcut'
            )
            
            if processed_image is not None:
                print(f"✓ Successfully processed: {image_path}")
                print(f"✓ Output shape: {processed_image.shape}")
                print("✓ Ready for feature extraction!")
            else:
                print("✗ Processing failed")

if __name__ == "__main__":
    print("Advanced Preprocessing Usage Guide")
    print("This guide shows how to use advanced features with Random Forest\n")
    
    # Run the examples
    simple_advanced_usage()
    quick_preprocessing_example()
    
    print("\nFor full demo with visualization, run: python demo_advanced_preprocessing.py")
