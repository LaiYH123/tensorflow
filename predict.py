"""
Prediction script using the already trained model
"""

import os
import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Add project modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing.image_preprocessing import preprocess_image
from features.feature_extraction import extract_all_features, combine_features
from models.random_forest_model import TomatoDiseaseClassifier
from config import FEATURE_TYPES

def predict_single_image(image_path, model_path="models/random_forest_20250902_231748.pkl"):
    """
    Predict disease for a single tomato leaf image
    
    Args:
        image_path (str): Path to the image file
        model_path (str): Path to the trained model
    """
    print("🍅 TOMATO DISEASE PREDICTION")
    print("=" * 40)
    
    # Load the trained model
    print("Loading trained model...")
    classifier = TomatoDiseaseClassifier()
    classifier.load_model(model_path)
    
    # Preprocess the image
    print(f"Processing image: {image_path}")
    image = preprocess_image(image_path)
    
    if image is None:
        print("❌ Error: Could not load or process the image")
        return
    
    # Extract features
    print("Extracting features...")
    feature_dict = extract_all_features(image, FEATURE_TYPES)
    features = combine_features(feature_dict)
    
    # Make prediction
    print("Making prediction...")
    predictions, probabilities = classifier.predict(features.reshape(1, -1))
    
    # Display results
    print("\n🎯 PREDICTION RESULTS:")
    print("-" * 30)
    print(f"Predicted Disease: {predictions[0]}")
    print(f"Confidence: {np.max(probabilities[0]):.2%}")
    
    # Show top 3 predictions
    print("\nTop 3 Possibilities:")
    top_3_indices = np.argsort(probabilities[0])[-3:][::-1]
    class_names = classifier.label_encoder.classes_
    
    for i, idx in enumerate(top_3_indices, 1):
        disease = class_names[idx]
        confidence = probabilities[0][idx]
        print(f"{i}. {disease}: {confidence:.2%}")
    
    # Display the image
    try:
        img = Image.open(image_path)
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.title(f"Prediction: {predictions[0]}\nConfidence: {np.max(probabilities[0]):.2%}")
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    except:
        print("Note: Could not display image")

def predict_from_test_folder():
    """
    Make predictions on images from the test folder
    """
    test_dir = "data/test"
    
    if not os.path.exists(test_dir):
        print("❌ Test directory not found")
        return
    
    print("🍅 BATCH PREDICTION FROM TEST FOLDER")
    print("=" * 45)
    
    # Get a few sample images from each class
    for class_name in os.listdir(test_dir):
        class_path = os.path.join(test_dir, class_name)
        if os.path.isdir(class_path):
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if image_files:
                # Take first image from this class
                sample_image = os.path.join(class_path, image_files[0])
                print(f"\n📁 Testing from {class_name}:")
                predict_single_image(sample_image)
                print("-" * 45)

def main():
    """
    Main function to run predictions
    """
    print("🍅 TOMATO DISEASE DETECTION - PREDICTION MODE")
    print("=" * 50)
    
    # Check if model exists
    model_path = "models/random_forest_20250902_231748.pkl"
    if not os.path.exists(model_path):
        print("❌ Trained model not found!")
        print("Please run 'main.py' first to train the model")
        return
    
    choice = input("""
Choose prediction mode:
1. Predict single image (enter image path)
2. Test on sample images from test folder
3. Exit

Enter your choice (1-3): """)
    
    if choice == "1":
        image_path = input("Enter the path to your tomato leaf image: ").strip('"')
        if os.path.exists(image_path):
            predict_single_image(image_path)
        else:
            print("❌ Image file not found!")
    
    elif choice == "2":
        predict_from_test_folder()
    
    elif choice == "3":
        print("👋 Goodbye!")
    
    else:
        print("❌ Invalid choice!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Program interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
