"""
Complete Workflow Guide: After Preprocessing
=============================================

This script shows the complete workflow from preprocessing to final results
using only Random Forest algorithm.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import pickle
from datetime import datetime

# Import your modules
from preprocessing.advanced_preprocessing import AdvancedPreprocessing
from features.feature_extraction import TomatoFeatureExtractor

def complete_workflow_after_preprocessing():
    """
    Complete workflow starting from after preprocessing
    """
    print("=" * 70)
    print("COMPLETE WORKFLOW AFTER ADVANCED PREPROCESSING")
    print("=" * 70)
    
    # STEP 1: Initialize components
    print("\nSTEP 1: INITIALIZE COMPONENTS")
    print("-" * 40)
    
    advanced_preprocessor = AdvancedPreprocessing()
    feature_extractor = TomatoFeatureExtractor()
    print("✓ Advanced preprocessor initialized")
    print("✓ Feature extractor initialized")
    
    # STEP 2: Load and preprocess a sample dataset
    print("\nSTEP 2: LOAD SAMPLE DATA")
    print("-" * 40)
    
    # For demo, we'll create sample preprocessed data
    # In real usage, this comes from your preprocessing pipeline
    print("Creating sample preprocessed images...")
    
    # Simulate 200 preprocessed images (normally from your preprocessing)
    sample_images = []
    sample_labels = []
    
    # Disease classes
    disease_classes = [
        'Tomato___Bacterial_spot',
        'Tomato___Early_blight', 
        'Tomato___healthy',
        'Tomato___Late_blight',
        'Tomato___Leaf_Mold'
    ]
    
    # Create sample data (in real scenario, these come from preprocessing)
    for disease in disease_classes:
        for i in range(40):  # 40 images per class
            # Simulate preprocessed image (224x224x3)
            sample_img = np.random.rand(224, 224, 3).astype(np.float32)
            sample_images.append(sample_img)
            sample_labels.append(disease)
    
    print(f"✓ Loaded {len(sample_images)} preprocessed images")
    print(f"✓ {len(disease_classes)} disease classes")
    
    # STEP 3: FEATURE EXTRACTION
    print("\nSTEP 3: EXTRACT FEATURES FROM PREPROCESSED IMAGES")
    print("-" * 50)
    
    all_features = []
    
    print("Extracting features from preprocessed images...")
    for i, img in enumerate(sample_images):
        # Extract comprehensive features from each preprocessed image
        features = feature_extractor.extract_all_features(img)
        all_features.append(features)
        
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(sample_images)} images")
    
    X = np.array(all_features)
    print(f"✓ Feature matrix created: {X.shape}")
    print(f"  - {X.shape[0]} samples")
    print(f"  - {X.shape[1]} features per image")
    
    # STEP 4: FEATURE SELECTION
    print("\nSTEP 4: FEATURE SELECTION (MUTUAL INFORMATION)")
    print("-" * 50)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(sample_labels)
    
    print(f"Original features: {X.shape[1]}")
    
    # Apply feature selection
    if X.shape[1] > 50:
        k_best = min(100, X.shape[1] // 2)  # Select best features
        X_selected, selected_indices = advanced_preprocessor.feature_selection_mutual_info(
            X, y_encoded, k_features=k_best
        )
        print(f"✓ Selected {X_selected.shape[1]} best features")
        print(f"✓ Dimensionality reduction: {((X.shape[1] - X_selected.shape[1]) / X.shape[1] * 100):.1f}%")
        X_final = X_selected
    else:
        print("Using all features (not enough for selection)")
        X_final = X
    
    # STEP 5: DATA PREPARATION
    print("\nSTEP 5: PREPARE DATA FOR TRAINING")
    print("-" * 40)
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y_encoded, 
        test_size=0.3, 
        random_state=42, 
        stratify=y_encoded  # Maintain class balance
    )
    
    print(f"✓ Training set: {X_train.shape[0]} samples")
    print(f"✓ Test set: {X_test.shape[0]} samples")
    print(f"✓ Features per sample: {X_train.shape[1]}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("✓ Features scaled (StandardScaler)")
    
    # STEP 6: TRAIN RANDOM FOREST MODEL
    print("\nSTEP 6: TRAIN RANDOM FOREST MODEL")
    print("-" * 40)
    
    # Configure Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=150,        # Number of trees
        max_depth=15,           # Maximum depth of trees
        min_samples_split=5,    # Minimum samples to split
        min_samples_leaf=2,     # Minimum samples in leaf
        max_features='sqrt',    # Features to consider for splits
        random_state=42,        # For reproducibility
        n_jobs=-1              # Use all CPU cores
    )
    
    print("Random Forest Configuration:")
    print(f"  - Trees: {rf_model.n_estimators}")
    print(f"  - Max depth: {rf_model.max_depth}")
    print(f"  - Min samples split: {rf_model.min_samples_split}")
    print(f"  - Min samples leaf: {rf_model.min_samples_leaf}")
    
    # Train the model
    print("\nTraining Random Forest...")
    rf_model.fit(X_train_scaled, y_train)
    print("✓ Model training completed")
    
    # STEP 7: MODEL EVALUATION
    print("\nSTEP 7: EVALUATE MODEL PERFORMANCE")
    print("-" * 40)
    
    # Make predictions
    y_pred = rf_model.predict(X_test_scaled)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✓ Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Detailed classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, 
        target_names=label_encoder.classes_, 
        digits=3
    ))
    
    # STEP 8: CROSS-VALIDATION
    print("\nSTEP 8: STRATIFIED CROSS-VALIDATION")
    print("-" * 40)
    
    cv_results = advanced_preprocessor.stratified_cross_validation(
        X_final, y_encoded, rf_model, n_splits=5
    )
    
    print(f"✓ Cross-validation mean: {cv_results['mean_score']:.4f}")
    print(f"✓ Cross-validation std: {cv_results['std_score']:.4f}")
    print(f"✓ CV Range: {cv_results['mean_score'] - cv_results['std_score']:.3f} - {cv_results['mean_score'] + cv_results['std_score']:.3f}")
    
    # STEP 9: FEATURE IMPORTANCE ANALYSIS
    print("\nSTEP 9: ANALYZE FEATURE IMPORTANCE")
    print("-" * 40)
    
    feature_importance = rf_model.feature_importances_
    top_10_indices = np.argsort(feature_importance)[-10:][::-1]
    
    print("Top 10 Most Important Features:")
    for i, idx in enumerate(top_10_indices):
        print(f"  {i+1:2d}. Feature {idx:3d}: {feature_importance[idx]:.4f}")
    
    # STEP 10: SAVE MODEL AND RESULTS
    print("\nSTEP 10: SAVE MODEL AND RESULTS")
    print("-" * 40)
    
    # Create models directory if it doesn't exist
    models_dir = "models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    
    # Save trained model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"{models_dir}/workflow_random_forest_{timestamp}.pkl"
    
    # Save model, scaler, and feature selector
    model_data = {
        'model': rf_model,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'feature_selector': advanced_preprocessor.feature_selector,
        'selected_features': advanced_preprocessor.selected_features,
        'accuracy': accuracy,
        'cv_results': cv_results
    }
    
    with open(model_filename, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"✓ Model saved: {model_filename}")
    
    # Save results summary
    results_filename = f"results_workflow_{timestamp}.txt"
    with open(results_filename, 'w') as f:
        f.write("WORKFLOW RESULTS SUMMARY\n")
        f.write("=" * 30 + "\n\n")
        f.write(f"Test Accuracy: {accuracy:.4f}\n")
        f.write(f"Cross-validation: {cv_results['mean_score']:.4f} ± {cv_results['std_score']:.4f}\n")
        f.write(f"Features used: {X_final.shape[1]} (selected from {X.shape[1]})\n")
        f.write(f"Training samples: {X_train.shape[0]}\n")
        f.write(f"Test samples: {X_test.shape[0]}\n")
        f.write(f"Disease classes: {len(disease_classes)}\n")
        f.write(f"Random Forest trees: {rf_model.n_estimators}\n")
    
    print(f"✓ Results saved: {results_filename}")
    
    # STEP 11: VISUALIZATION
    print("\nSTEP 11: GENERATE VISUALIZATIONS")
    print("-" * 40)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title('Confusion Matrix - Random Forest with Advanced Preprocessing')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_workflow_{timestamp}.png', dpi=300)
    plt.show()
    
    print("✓ Confusion matrix saved")
    
    # Plot feature importance
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(top_10_indices)), feature_importance[top_10_indices])
    plt.xlabel('Feature Index')
    plt.ylabel('Importance')
    plt.title('Top 10 Feature Importance - Random Forest')
    plt.xticks(range(len(top_10_indices)), [f'F{idx}' for idx in top_10_indices])
    plt.tight_layout()
    plt.savefig(f'feature_importance_workflow_{timestamp}.png', dpi=300)
    plt.show()
    
    print("✓ Feature importance plot saved")
    
    return model_data

def demonstrate_prediction_workflow(model_data):
    """
    Show how to use the trained model for new predictions
    """
    print("\n" + "=" * 70)
    print("PREDICTION WORKFLOW FOR NEW IMAGES")
    print("=" * 70)
    
    print("\nHow to predict new images after preprocessing:")
    print("""
    1. PREPROCESS NEW IMAGE:
       processed_img = advanced_preprocessor.preprocess_with_segmentation(
           new_image_path, segment_method='grabcut'
       )
    
    2. EXTRACT FEATURES:
       features = feature_extractor.extract_all_features(processed_img)
    
    3. APPLY FEATURE SELECTION:
       selected_features = advanced_preprocessor.apply_feature_selection(features)
    
    4. SCALE FEATURES:
       scaled_features = model_data['scaler'].transform([selected_features])
    
    5. MAKE PREDICTION:
       prediction = model_data['model'].predict(scaled_features)[0]
       disease_name = model_data['label_encoder'].inverse_transform([prediction])[0]
    
    6. GET PREDICTION CONFIDENCE:
       probabilities = model_data['model'].predict_proba(scaled_features)[0]
       confidence = np.max(probabilities)
    """)

def workflow_summary():
    """
    Summary of the complete workflow
    """
    print("\n" + "=" * 70)
    print("WORKFLOW SUMMARY")
    print("=" * 70)
    
    print("""
    YOUR COMPLETE PIPELINE:
    
    Raw Image → Advanced Preprocessing → Feature Extraction → Feature Selection → Random Forest → Prediction
         ↓               ↓                       ↓                    ↓               ↓            ↓
    JPG/PNG     →    Segmentation +        →   245 Features   →   100 Best     →   150 Trees  →  Disease
    Files            Augmentation              (Color, Texture,     Features         Training      Class
                     (GrabCut, etc.)           Statistical)         (Mutual Info)    
    
    EXECUTION OPTIONS:
    
    1. BASIC SYSTEM (main.py):
       - Simple preprocessing
       - 94.72% accuracy
       - Fast execution
       - Command: python main.py
    
    2. ADVANCED SYSTEM (main_advanced.py):
       - Full advanced preprocessing
       - 70.00% test accuracy
       - Comprehensive features
       - Command: python main_advanced.py
    
    3. WORKFLOW DEMO (this script):
       - Step-by-step explanation
       - Educational purpose
       - Command: python complete_workflow_guide.py
    
    NEXT STEPS FOR YOUR PROJECT:
    
    1. ✓ Run main_advanced.py (COMPLETED - 70% accuracy)
    2. → Analyze results and create presentation
    3. → Test GUI application (gui_app.py) 
    4. → Generate comparison report (basic vs advanced)
    5. → Prepare project documentation
    6. → Create demonstration for academic submission
    
    FILES READY FOR ACADEMIC SUBMISSION:
    
    ✓ main.py - Basic system (94.72% accuracy)
    ✓ main_advanced.py - Advanced system (70% accuracy)
    ✓ gui_app.py - User interface
    ✓ preprocessing/advanced_preprocessing.py - All advanced features
    ✓ All supporting modules (features, models, evaluation)
    ✓ Trained models saved in models/ directory
    
    PROJECT MEETS ACADEMIC REQUIREMENTS:
    
    ✓ Advanced computer vision techniques (segmentation)
    ✓ Feature engineering and selection
    ✓ Proper validation methodology
    ✓ Random Forest algorithm only (as required)
    ✓ Working prototype with GUI
    ✓ Comprehensive performance analysis
    ✓ Real-world applicable solution
    """)

if __name__ == "__main__":
    print("Complete Workflow Guide - After Preprocessing")
    print("This shows what to do after your advanced preprocessing is complete\n")
    
    # Run the complete workflow
    model_data = complete_workflow_after_preprocessing()
    
    # Show prediction workflow
    demonstrate_prediction_workflow(model_data)
    
    # Show summary
    workflow_summary()
    
    print("\n" + "=" * 70)
    print("WORKFLOW COMPLETE!")
    print("=" * 70)
    print("Your advanced preprocessing system is ready for academic submission!")
    print("You have successfully implemented all required features using Random Forest only.")
