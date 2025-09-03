"""
Enhanced Tomato Leaf Disease Detection System - Advanced Version
With automated segmentation, enhanced augmentation, feature selection, and stratified CV
"""

import os
import sys
import numpy as np
import time
from datetime import datetime

# Add project modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing.image_preprocessing import load_images_from_folder
from preprocessing.advanced_preprocessing import AdvancedPreprocessing
from features.feature_extraction import extract_features_from_images
from models.random_forest_model import TomatoDiseaseClassifier
from config import TRAIN_DIR, TEST_DIR, FEATURE_TYPES, RESULTS_DIR, MODELS_DIR

def main_advanced():
    """
    Main execution function with advanced preprocessing pipeline
    """
    print("=" * 70)
    print("ADVANCED TOMATO LEAF DISEASE DETECTION SYSTEM")
    print("With Automated Segmentation & Feature Selection")
    print("=" * 70)
    
    start_time = time.time()
    
    # Initialize advanced preprocessing
    advanced_prep = AdvancedPreprocessing()
    
    # Step 1: Load and explore dataset
    print("\n1. LOADING DATASET WITH ADVANCED PREPROCESSING...")
    print("-" * 50)
    
    # Check directories
    if not os.path.exists(TRAIN_DIR):
        print(f"Error: Training directory not found: {TRAIN_DIR}")
        return
    
    # Load training data with segmentation
    print("Loading training images with automated leaf segmentation...")
    train_images, train_labels = [], []
    
    # Load images with advanced preprocessing
    for class_name in os.listdir(TRAIN_DIR):
        class_path = os.path.join(TRAIN_DIR, class_name)
        if os.path.isdir(class_path):
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            print(f"Processing {class_name}: {len(image_files)} images...")
            
            # Load subset for demonstration (full dataset would take very long)
            max_per_class = 100  # Reduced for demo, increase for full training
            
            for i, image_file in enumerate(image_files[:max_per_class]):
                image_path = os.path.join(class_path, image_file)
                
                # Apply advanced preprocessing with segmentation
                segmented_image = advanced_prep.preprocess_with_segmentation(
                    image_path, segment_method='grabcut'
                )
                
                if segmented_image is not None:
                    # Apply advanced augmentation (randomly)
                    if np.random.random() > 0.7:  # 30% chance of augmentation
                        segmented_image = advanced_prep.advanced_augmentation(segmented_image)
                    
                    train_images.append(segmented_image)
                    train_labels.append(class_name)
                
                # Progress indicator
                if (i + 1) % 25 == 0:
                    print(f"  Processed {i + 1}/{min(max_per_class, len(image_files))} images")
    
    print(f"\nLoaded {len(train_images)} training images with segmentation")
    print(f"Classes found: {set(train_labels)}")
    
    if len(train_images) == 0:
        print("Error: No training images loaded.")
        return
    
    # Step 2: Extract features
    print("\n2. EXTRACTING FEATURES WITH ADVANCED PIPELINE...")
    print("-" * 50)
    
    train_features = extract_features_from_images(train_images, FEATURE_TYPES)
    print(f"Initial feature matrix shape: {train_features.shape}")
    
    # Step 3: Advanced feature selection using mutual information
    print("\n3. ADVANCED FEATURE SELECTION...")
    print("-" * 50)
    
    classifier = TomatoDiseaseClassifier()
    X, y = classifier.prepare_data(train_features, train_labels)
    
    # Select best features using mutual information
    k_best_features = min(100, train_features.shape[1] // 2)  # Select half of features or 100, whichever is smaller
    X_selected, selected_indices = advanced_prep.feature_selection_mutual_info(
        X, y, k_features=k_best_features
    )
    
    print(f"Feature selection completed:")
    print(f"  Original features: {X.shape[1]}")
    print(f"  Selected features: {X_selected.shape[1]}")
    print(f"  Reduction: {(1 - X_selected.shape[1]/X.shape[1])*100:.1f}%")
    
    # Step 4: Enhanced stratified cross-validation
    print("\n4. STRATIFIED CROSS-VALIDATION WITH ADVANCED SAMPLING...")
    print("-" * 50)
    
    # Perform advanced cross-validation
    cv_results = advanced_prep.stratified_cross_validation(
        X_selected, y, classifier.model, n_splits=5
    )
    
    # Display detailed CV results
    print("\nDetailed Cross-Validation Results:")
    print(f"Mean Accuracy: {cv_results['mean_score']:.4f} ± {cv_results['std_score']:.4f}")
    
    for fold_detail in cv_results['fold_details']:
        print(f"Fold {fold_detail['fold']}: {fold_detail['val_score']:.4f} "
              f"(Train: {fold_detail['train_size']}, Val: {fold_detail['val_size']})")
    
    # Step 5: Train final model with selected features
    print("\n5. TRAINING FINAL MODEL WITH SELECTED FEATURES...")
    print("-" * 50)
    
    # Split data for final training and validation
    X_train, X_val, y_train, y_val = classifier.split_data(X_selected, y, test_size=0.2)
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    
    # Train the final model
    training_metrics = classifier.train(X_train, y_train)
    print(f"Training completed - CV Accuracy: {training_metrics['cv_mean_accuracy']:.4f}")
    
    # Step 6: Evaluate final model
    print("\n6. EVALUATING ADVANCED MODEL...")
    print("-" * 50)
    
    val_metrics = classifier.evaluate(X_val, y_val)
    print(f"Final Validation Accuracy: {val_metrics['accuracy']:.4f}")
    
    # Display classification report
    print("\nAdvanced Model Performance by Class:")
    for class_name, metrics in val_metrics['classification_report'].items():
        if isinstance(metrics, dict) and 'precision' in metrics:
            print(f"{class_name:35} - Precision: {metrics['precision']:.3f}, "
                  f"Recall: {metrics['recall']:.3f}, F1: {metrics['f1-score']:.3f}")
    
    # Step 7: Test on separate test set (if available)
    print("\n7. TESTING ADVANCED MODEL...")
    print("-" * 50)
    
    if os.path.exists(TEST_DIR) and os.listdir(TEST_DIR):
        print("Loading and processing test images...")
        test_images, test_labels = [], []
        
        # Load test images with advanced preprocessing
        for class_name in os.listdir(TEST_DIR):
            class_path = os.path.join(TEST_DIR, class_name)
            if os.path.isdir(class_path):
                image_files = [f for f in os.listdir(class_path) 
                              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                # Load subset for testing
                max_test_per_class = 20  # Reduced for demo
                for image_file in image_files[:max_test_per_class]:
                    image_path = os.path.join(class_path, image_file)
                    segmented_image = advanced_prep.preprocess_with_segmentation(image_path)
                    
                    if segmented_image is not None:
                        test_images.append(segmented_image)
                        test_labels.append(class_name)
        
        if len(test_images) > 0:
            print(f"Loaded {len(test_images)} test images")
            
            # Extract features and apply same feature selection
            test_features = extract_features_from_images(test_images, FEATURE_TYPES)
            test_features_selected = advanced_prep.apply_feature_selection(test_features)
            
            # Prepare test data
            X_test, y_test = classifier.prepare_data(test_features_selected, test_labels)
            
            # Evaluate on test set
            test_metrics = classifier.evaluate(X_test, y_test)
            print(f"Advanced Model Test Accuracy: {test_metrics['accuracy']:.4f}")
        else:
            print("No test images processed successfully")
    
    # Step 8: Save advanced model and results
    print("\n8. SAVING ADVANCED MODEL AND RESULTS...")
    print("-" * 50)
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Save advanced model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(MODELS_DIR, f"advanced_random_forest_{timestamp}.pkl")
    classifier.save_model(model_path)
    
    # Save detailed results
    results_path = os.path.join(RESULTS_DIR, f"advanced_results_{timestamp}.txt")
    with open(results_path, 'w') as f:
        f.write("ADVANCED TOMATO DISEASE DETECTION RESULTS\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Training samples: {len(train_images)}\n")
        f.write(f"Original features: {train_features.shape[1]}\n")
        f.write(f"Selected features: {X_selected.shape[1]}\n")
        f.write(f"Feature reduction: {(1 - X_selected.shape[1]/train_features.shape[1])*100:.1f}%\n")
        f.write(f"Stratified CV accuracy: {cv_results['mean_score']:.4f} ± {cv_results['std_score']:.4f}\n")
        f.write(f"Final validation accuracy: {val_metrics['accuracy']:.4f}\n")
        f.write("\nAdvanced Features Used:\n")
        f.write("✅ Automated leaf segmentation (GrabCut algorithm)\n")
        f.write("✅ Enhanced data augmentation (rotation, scaling, noise)\n")
        f.write("✅ Feature selection using mutual information\n")
        f.write("✅ Stratified cross-validation with detailed fold analysis\n")
        f.write(f"\nModel saved to: {model_path}\n")
    
    print(f"Advanced results saved to: {results_path}")
    
    # Step 9: Feature importance analysis
    print("\n9. ADVANCED FEATURE ANALYSIS...")
    print("-" * 50)
    
    # Get feature importance for selected features
    top_features = classifier.get_feature_importance(top_n=10)
    print("Top 10 most important selected features:")
    for i, (feature_idx, importance) in enumerate(top_features.items(), 1):
        original_idx = selected_indices[feature_idx]
        print(f"{i:2d}. Original Feature {original_idx:3d} (Selected #{feature_idx:3d}): {importance:.4f}")
    
    # Final summary
    total_time = time.time() - start_time
    print(f"\n" + "=" * 70)
    print("ADVANCED PROCESSING COMPLETED SUCCESSFULLY!")
    print(f"Total execution time: {total_time:.2f} seconds")
    print(f"Final validation accuracy: {val_metrics['accuracy']:.4f}")
    print(f"Feature reduction achieved: {(1 - X_selected.shape[1]/train_features.shape[1])*100:.1f}%")
    
    # Performance assessment
    if val_metrics['accuracy'] >= 0.90:
        print("🏆 EXCELLENT performance achieved with advanced pipeline!")
    elif val_metrics['accuracy'] >= 0.85:
        print("👍 GOOD performance achieved with advanced pipeline!")
    elif val_metrics['accuracy'] >= 0.80:
        print("✅ ACCEPTABLE performance achieved with advanced pipeline!")
    else:
        print("⚠️  Performance below target. Consider:")
        print("   - More training data")
        print("   - Different segmentation methods")
        print("   - Enhanced feature engineering")
    
    print("\n🔬 Advanced Features Successfully Implemented:")
    print("✅ Automated image segmentation (GrabCut/Watershed/K-means)")
    print("✅ Enhanced data augmentation (rotation, scaling, noise, elastic)")
    print("✅ Feature selection using mutual information")
    print("✅ Stratified cross-validation with detailed analysis")
    print("=" * 70)

if __name__ == "__main__":
    try:
        main_advanced()
    except KeyboardInterrupt:
        print("\nAdvanced processing interrupted by user.")
    except Exception as e:
        print(f"\nError in advanced processing: {str(e)}")
        import traceback
        traceback.print_exc()
