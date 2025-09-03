"""
Tomato Leaf Disease Detection System - Main Script
Random Forest Implementation
"""

import os
import sys
import numpy as np
import time
from datetime import datetime

# Add project modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing.image_preprocessing import load_images_from_folder
from features.feature_extraction import extract_features_from_images
from models.random_forest_model import TomatoDiseaseClassifier
from config import TRAIN_DIR, TEST_DIR, FEATURE_TYPES, RESULTS_DIR, MODELS_DIR

def main():
    """
    Main execution function for tomato disease detection
    """
    print("=" * 60)
    print("TOMATO LEAF DISEASE DETECTION SYSTEM")
    print("Random Forest Implementation")
    print("=" * 60)
    
    start_time = time.time()
    
    # Step 1: Load and explore dataset
    print("\n1. LOADING DATASET...")
    print("-" * 30)
    
    # Check if data directories exist
    if not os.path.exists(TRAIN_DIR):
        print(f"Error: Training directory not found: {TRAIN_DIR}")
        print("Please organize your dataset in the data/train/ folder")
        return
    
    if not os.path.exists(TEST_DIR):
        print(f"Error: Test directory not found: {TEST_DIR}")
        print("Please organize your dataset in the data/test/ folder")
        return
    
    # Count images per class
    print("Dataset Overview:")
    for dataset_type, path in [("Training", TRAIN_DIR), ("Testing", TEST_DIR)]:
        print(f"\n{dataset_type} Data:")
        if os.path.exists(path):
            for disease in os.listdir(path):
                disease_path = os.path.join(path, disease)
                if os.path.isdir(disease_path):
                    count = len([f for f in os.listdir(disease_path) 
                               if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                    print(f"  {disease}: {count} images")
    
    # Step 2: Load training data
    print("\n2. LOADING TRAINING IMAGES...")
    print("-" * 30)
    
    train_images, train_labels = load_images_from_folder(TRAIN_DIR)
    print(f"Loaded {len(train_images)} training images")
    print(f"Classes found: {set(train_labels)}")
    
    if len(train_images) == 0:
        print("Error: No training images loaded. Please check your dataset structure.")
        return
    
    # Step 3: Extract features from training data
    print("\n3. EXTRACTING FEATURES...")
    print("-" * 30)
    print(f"Feature types: {FEATURE_TYPES}")
    
    train_features = extract_features_from_images(train_images, FEATURE_TYPES)
    print(f"Feature matrix shape: {train_features.shape}")
    print(f"Features per image: {train_features.shape[1]}")
    
    # Step 4: Initialize and train model
    print("\n4. TRAINING MODEL...")
    print("-" * 30)
    
    classifier = TomatoDiseaseClassifier()
    
    # Prepare data
    X, y = classifier.prepare_data(train_features, train_labels)
    
    # Split data for validation
    X_train, X_val, y_train, y_val = classifier.split_data(X, y, test_size=0.2)
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Validation set size: {X_val.shape[0]}")
    
    # Train the model
    training_metrics = classifier.train(X_train, y_train)
    
    print(f"Cross-validation accuracy: {training_metrics['cv_mean_accuracy']:.4f} ± {training_metrics['cv_std_accuracy']:.4f}")
    
    # Step 5: Evaluate on validation set
    print("\n5. VALIDATING MODEL...")
    print("-" * 30)
    
    val_metrics = classifier.evaluate(X_val, y_val)
    print(f"Validation accuracy: {val_metrics['accuracy']:.4f}")
    
    # Print classification report
    print("\nClassification Report:")
    for class_name, metrics in val_metrics['classification_report'].items():
        if isinstance(metrics, dict) and 'precision' in metrics:
            print(f"{class_name:30} - Precision: {metrics['precision']:.3f}, "
                  f"Recall: {metrics['recall']:.3f}, F1: {metrics['f1-score']:.3f}")
    
    # Step 6: Test on separate test set (if available)
    print("\n6. TESTING MODEL...")
    print("-" * 30)
    
    if os.path.exists(TEST_DIR) and os.listdir(TEST_DIR):
        test_images, test_labels = load_images_from_folder(TEST_DIR)
        print(f"Loaded {len(test_images)} test images")
        
        if len(test_images) > 0:
            test_features = extract_features_from_images(test_images, FEATURE_TYPES)
            X_test, y_test = classifier.prepare_data(test_features, test_labels)
            
            test_metrics = classifier.evaluate(X_test, y_test)
            print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
        else:
            print("No test images found in test directory")
    else:
        print("Test directory not found or empty, skipping separate test evaluation")
    
    # Step 7: Save model and results
    print("\n7. SAVING RESULTS...")
    print("-" * 30)
    
    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Save model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(MODELS_DIR, f"random_forest_{timestamp}.pkl")
    classifier.save_model(model_path)
    
    # Save results summary
    results_path = os.path.join(RESULTS_DIR, f"results_{timestamp}.txt")
    with open(results_path, 'w') as f:
        f.write("TOMATO DISEASE DETECTION RESULTS\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Training samples: {X_train.shape[0]}\n")
        f.write(f"Validation samples: {X_val.shape[0]}\n")
        f.write(f"Feature dimensions: {train_features.shape[1]}\n")
        f.write(f"Cross-validation accuracy: {training_metrics['cv_mean_accuracy']:.4f} ± {training_metrics['cv_std_accuracy']:.4f}\n")
        f.write(f"Validation accuracy: {val_metrics['accuracy']:.4f}\n")
        f.write("\nModel saved to: " + model_path + "\n")
    
    print(f"Results saved to: {results_path}")
    
    # Step 8: Display feature importance
    print("\n8. FEATURE IMPORTANCE...")
    print("-" * 30)
    
    top_features = classifier.get_feature_importance(top_n=10)
    print("Top 10 most important features:")
    for i, (feature_idx, importance) in enumerate(top_features.items(), 1):
        print(f"{i:2d}. Feature {feature_idx:3d}: {importance:.4f}")
    
    # Final summary
    total_time = time.time() - start_time
    print(f"\n" + "=" * 60)
    print("PROCESS COMPLETED SUCCESSFULLY!")
    print(f"Total execution time: {total_time:.2f} seconds")
    print(f"Final validation accuracy: {val_metrics['accuracy']:.4f}")
    
    # Performance assessment
    if val_metrics['accuracy'] >= 0.90:
        print("🏆 EXCELLENT performance achieved!")
    elif val_metrics['accuracy'] >= 0.85:
        print("👍 GOOD performance achieved!")
    elif val_metrics['accuracy'] >= 0.80:
        print("✅ ACCEPTABLE performance achieved!")
    else:
        print("⚠️  Performance below target. Consider:")
        print("   - More training data")
        print("   - Feature engineering")
        print("   - Hyperparameter tuning")
    
    print("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProcess interrupted by user.")
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
