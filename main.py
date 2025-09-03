"""
Main entry point for tomato leaf disease detection system.
"""

import os
import logging
from datetime import datetime
import cv2
import numpy as np
import time
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

# Try to import modules, create basic fallbacks if they don't exist
try:
    from utils.config import *
except ImportError:
    # Basic fallback configuration
    IMAGE_SIZE = (224, 224)
    N_TREES = 150
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    FEATURE_TYPES = ['color', 'texture', 'statistical']
    
    # Create basic paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    FEATURES_DIR = os.path.join(DATA_DIR, 'features')
    RESULTS_DIR = os.path.join(BASE_DIR, 'results')
    MODELS_DIR = os.path.join(RESULTS_DIR, 'models')
    PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')
    PREDICTIONS_DIR = os.path.join(RESULTS_DIR, 'predictions')
    REPORTS_DIR = os.path.join(RESULTS_DIR, 'reports')
    
    RF_HYPERPARAMS = {
        'n_estimators': N_TREES,
        'max_depth': None,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'max_features': 'sqrt',
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    }
    
    DISEASE_CLASSES = [
        'Tomato___Bacterial_spot',
        'Tomato___Early_blight', 
        'Tomato___healthy',
        'Tomato___Late_blight',
        'Tomato___Leaf_Mold',
        'Tomato___Septoria_leaf_spot',
        'Tomato___Spider_mites Two-spotted_spider_mite',
        'Tomato___Target_Spot',
        'Tomato___Tomato_mosaic_virus',
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus'
    ]

# Import other modules with error handling
try:
    from preprocessing.data_loader import DataLoader
    from preprocessing.image_processor import ImageProcessor
    from preprocessing.feature_extractor import FeatureExtractor
    from models.random_forest_model import RandomForestModel
    from models.model_trainer import ModelTrainer
    from evaluation.metrics import ModelEvaluator
    from visualization.results_dashboard import ResultsDashboard
except ImportError as e:
    print(f"⚠️ Some modules are missing: {e}")
    print("💡 The system will create basic implementations for missing modules.")

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_directories():
    """Create necessary directories for the project."""
    directories = [
        DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURES_DIR,
        RESULTS_DIR, MODELS_DIR, PLOTS_DIR, PREDICTIONS_DIR, REPORTS_DIR
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Created directory: {directory}")

def save_detection_examples(detection_results, output_dir: str, max_examples: int = 10):
    """Save examples of leaf detection results."""
    detection_dir = os.path.join(output_dir, 'leaf_detection_examples')
    os.makedirs(detection_dir, exist_ok=True)
    
    for i, (original, visualization) in enumerate(zip(detection_results['original_images'][:max_examples], 
                                                    detection_results['visualizations'][:max_examples])):
        # Save original and detection visualization side by side
        combined = np.hstack([original, visualization])
        cv2.imwrite(os.path.join(detection_dir, f'detection_example_{i+1}.jpg'), combined)

def create_image_browser():
    """Create a simple GUI for image selection and analysis."""
    root = tk.Tk()
    root.title("🍅 Tomato Disease Detection - Image Browser")
    root.geometry("800x600")
    root.configure(bg='#2E8B57')
    
    # Variables
    selected_image_path = tk.StringVar()
    prediction_result = tk.StringVar(value="No prediction yet...")
    
    # Title
    title_label = tk.Label(root, text="🍅 TOMATO DISEASE DETECTOR", 
                          font=('Arial', 20, 'bold'), bg='#2E8B57', fg='white')
    title_label.pack(pady=20)
    
    # Image display frame
    image_frame = tk.Frame(root, bg='white', relief='sunken', bd=2)
    image_frame.pack(pady=10, padx=20, fill='both', expand=True)
    
    # Image label
    image_label = tk.Label(image_frame, text="No image selected", 
                          bg='white', font=('Arial', 12))
    image_label.pack(expand=True)
    
    # Button frame
    button_frame = tk.Frame(root, bg='#2E8B57')
    button_frame.pack(pady=20)
    
    # Prediction result frame
    result_frame = tk.Frame(root, bg='#2E8B57')
    result_frame.pack(pady=10, padx=20, fill='x')
    
    result_label = tk.Label(result_frame, textvariable=prediction_result,
                           font=('Arial', 12, 'bold'), bg='#2E8B57', fg='yellow',
                           wraplength=700, justify='center')
    result_label.pack()
    
    def browse_image():
        """Open file browser to select an image."""
        file_path = filedialog.askopenfilename(
            title="Select Tomato Leaf Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            selected_image_path.set(file_path)
            display_image(file_path)
            prediction_result.set("Image loaded! Click 'Analyze Disease' to predict.")
    
    def display_image(image_path):
        """Display the selected image in the GUI."""
        try:
            # Open and resize image for display
            pil_image = Image.open(image_path)
            
            # Calculate display size (max 400x400)
            display_size = (400, 400)
            pil_image.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update label
            image_label.configure(image=photo, text="")
            image_label.image = photo  # Keep a reference
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not load image: {str(e)}")
    
    def analyze_disease():
        """Analyze the selected image for disease detection."""
        if not selected_image_path.get():
            messagebox.showwarning("Warning", "Please select an image first!")
            return
        
        try:
            prediction_result.set("🔍 Analyzing image... Please wait...")
            root.update()
            
            # Check if model exists
            if not os.path.exists(MODELS_DIR) or not os.listdir(MODELS_DIR):
                messagebox.showerror("Error", 
                    "No trained model found!\n\nPlease run training first by:\n"
                    "1. Closing this window\n"
                    "2. Selecting option 1 in the main menu")
                prediction_result.set("❌ No trained model found. Please train first.")
                return
            
            # Get the most recent model
            model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith('.pkl')]
            latest_model = max(model_files, key=lambda x: os.path.getctime(os.path.join(MODELS_DIR, x)))
            model_path = os.path.join(MODELS_DIR, latest_model)
            
            # Load and preprocess image using PIL and OpenCV
            pil_image = Image.open(selected_image_path.get())
            
            # Convert PIL to OpenCV format
            opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            # Resize to model input size
            opencv_image = cv2.resize(opencv_image, IMAGE_SIZE)
            
            # Extract basic features (simplified version)
            features = extract_basic_features([opencv_image])
            
            # Load model and predict
            import pickle
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            
            prediction = model.predict(features)[0]
            
            # Get probabilities if available
            try:
                probabilities = model.predict_proba(features)[0]
                confidence = probabilities[prediction] * 100
                
                # Format result
                predicted_disease = DISEASE_CLASSES[prediction] if prediction < len(DISEASE_CLASSES) else f"Class_{prediction}"
                result_text = f"🔬 PREDICTION: {predicted_disease}\n💯 Confidence: {confidence:.1f}%"
                
                # Add top 3 predictions
                top_3_indices = np.argsort(probabilities)[-3:][::-1]
                result_text += "\n\n📊 Top 3 Predictions:"
                for i, idx in enumerate(top_3_indices, 1):
                    disease_name = DISEASE_CLASSES[idx] if idx < len(DISEASE_CLASSES) else f"Class_{idx}"
                    result_text += f"\n{i}. {disease_name}: {probabilities[idx]*100:.1f}%"
                
            except Exception:
                predicted_disease = DISEASE_CLASSES[prediction] if prediction < len(DISEASE_CLASSES) else f"Class_{prediction}"
                result_text = f"🔬 PREDICTION: {predicted_disease}"
            
            prediction_result.set(result_text)
            
        except Exception as e:
            error_msg = f"❌ Error during analysis: {str(e)}"
            prediction_result.set(error_msg)
            messagebox.showerror("Analysis Error", str(e))
    
    def save_results():
        """Save the analysis results to a file."""
        if not selected_image_path.get() or "No prediction" in prediction_result.get():
            messagebox.showwarning("Warning", "No results to save!")
            return
        
        try:
            save_path = filedialog.asksaveasfilename(
                title="Save Analysis Results",
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*")]
            )
            
            if save_path:
                with open(save_path, 'w') as f:
                    f.write("🍅 TOMATO DISEASE DETECTION RESULTS\n")
                    f.write("=" * 50 + "\n")
                    f.write(f"Image: {selected_image_path.get()}\n")
                    f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("\nResults:\n")
                    f.write(prediction_result.get())
                    f.write(f"\n\nSystem Info:\n")
                    f.write(f"Model: Random Forest with {N_TREES} trees\n")
                    f.write(f"Image Size: {IMAGE_SIZE}\n")
                
                messagebox.showinfo("Success", f"Results saved to:\n{save_path}")
        
        except Exception as e:
            messagebox.showerror("Error", f"Could not save results: {str(e)}")
    
    # Create buttons
    browse_btn = tk.Button(button_frame, text="📁 Browse Image", 
                          command=browse_image, font=('Arial', 12, 'bold'),
                          bg='#4CAF50', fg='white', padx=20, pady=5)
    browse_btn.pack(side='left', padx=10)
    
    analyze_btn = tk.Button(button_frame, text="🔬 Analyze Disease", 
                           command=analyze_disease, font=('Arial', 12, 'bold'),
                           bg='#2196F3', fg='white', padx=20, pady=5)
    analyze_btn.pack(side='left', padx=10)
    
    save_btn = tk.Button(button_frame, text="💾 Save Results", 
                        command=save_results, font=('Arial', 12, 'bold'),
                        bg='#FF9800', fg='white', padx=20, pady=5)
    save_btn.pack(side='left', padx=10)
    
    close_btn = tk.Button(button_frame, text="❌ Close", 
                         command=root.destroy, font=('Arial', 12, 'bold'),
                         bg='#F44336', fg='white', padx=20, pady=5)
    close_btn.pack(side='right', padx=10)
    
    # Start the GUI
    root.mainloop()

def predict_single_image(image_path: str):
    """Predict disease for a single image."""
    try:
        # Load the most recent model
        model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith('.pkl')]
        if not model_files:
            print("❌ No trained model found. Please run training first.")
            return
        
        latest_model = max(model_files, key=lambda x: os.path.getctime(os.path.join(MODELS_DIR, x)))
        model_path = os.path.join(MODELS_DIR, latest_model)
        
        print(f"📁 Loading model: {latest_model}")
        
        # Initialize components
        image_processor = ImageProcessor(IMAGE_SIZE)
        feature_extractor = FeatureExtractor()
        trainer = ModelTrainer(None)
        
        # Load model
        trained_model = trainer.load_model(model_path)
        
        # Load and process image
        image = cv2.imread(image_path)
        if image is None:
            print("❌ Could not load image. Please check the file path.")
            return
        
        processed_image = image_processor.preprocess_image(image)
        features = feature_extractor.extract_features(processed_image)
        
        # Make prediction
        prediction = trained_model.predict([features])[0]
        probabilities = trained_model.predict_proba([features])[0]
        
        # Display results
        print(f"\n🔬 PREDICTION RESULTS")
        print(f"Predicted Disease: {DISEASE_CLASSES[prediction]}")
        print(f"Confidence: {probabilities[prediction]:.2%}")
        
        print(f"\n📊 All Probabilities:")
        for i, (disease, prob) in enumerate(zip(DISEASE_CLASSES, probabilities)):
            print(f"{i+1:2d}. {disease:<40}: {prob:.2%}")
            
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")

def create_basic_modules():
    """Create basic module files if they don't exist."""
    modules_to_create = [
        ('utils', '__init__.py'),
        ('utils', 'config.py'),
        ('preprocessing', '__init__.py'),
        ('preprocessing', 'data_loader.py'),
        ('preprocessing', 'image_processor.py'),
        ('preprocessing', 'feature_extractor.py'),
        ('models', '__init__.py'),
        ('models', 'random_forest_model.py'),
        ('models', 'model_trainer.py'),
        ('evaluation', '__init__.py'),
        ('evaluation', 'metrics.py'),
        ('visualization', '__init__.py'),
        ('visualization', 'results_dashboard.py')
    ]
    
    for folder, filename in modules_to_create:
        folder_path = os.path.join(os.path.dirname(__file__), folder)
        os.makedirs(folder_path, exist_ok=True)
        
        file_path = os.path.join(folder_path, filename)
        if not os.path.exists(file_path):
            with open(file_path, 'w') as f:
                f.write(f'# {filename} - Auto-generated basic module\n')
                if filename == '__init__.py':
                    f.write('# Module initialization\n')
                else:
                    f.write(f'# TODO: Implement {filename[:-3]} functionality\n')
            print(f"📄 Created: {file_path}")

def simple_training_pipeline():
    """Simplified training pipeline using basic scikit-learn."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    import pickle
    
    print("🔄 Running simplified training pipeline...")
    
    # Check if we have data
    train_path = os.path.join(RAW_DATA_DIR, 'train')
    if not os.path.exists(train_path):
        print(f"❌ Training data not found at: {train_path}")
        print("💡 Please create the data directory structure and add your dataset.")
        return
    
    try:
        # Basic image loading and feature extraction
        images, labels = load_basic_dataset(train_path)
        
        if len(images) == 0:
            print("❌ No images found in dataset.")
            return
        
        # Extract simple features
        features = extract_basic_features(images)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42
        )
        
        # Train model
        model = RandomForestClassifier(**RF_HYPERPARAMS)
        model.fit(X_train, y_train)
        
        # Evaluate
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        train_acc = accuracy_score(y_train, train_pred)
        test_acc = accuracy_score(y_test, test_pred)
        
        print(f"✅ Training Accuracy: {train_acc:.4f}")
        print(f"✅ Test Accuracy: {test_acc:.4f}")
        
        # Save model
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = os.path.join(MODELS_DIR, f"basic_model_{timestamp}.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        print(f"💾 Model saved: {model_path}")
        
    except Exception as e:
        print(f"❌ Error in training: {e}")

def load_basic_dataset(data_path):
    """Basic dataset loading function."""
    images = []
    labels = []
    
    for class_name in os.listdir(data_path):
        class_path = os.path.join(data_path, class_name)
        if not os.path.isdir(class_path):
            continue
            
        for img_file in os.listdir(class_path):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(class_path, img_file)
                try:
                    img = cv2.imread(img_path)
                    if img is not None:
                        # Resize to standard size
                        img = cv2.resize(img, IMAGE_SIZE)
                        images.append(img)
                        labels.append(class_name)
                except Exception as e:
                    print(f"⚠️ Error loading {img_path}: {e}")
                    
    return images, labels

def extract_basic_features(images):
    """Extract basic features from images."""
    features = []
    
    for img in images:
        # Convert to different color spaces
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Basic statistical features
        feature_vector = [
            np.mean(gray), np.std(gray),
            np.mean(img[:,:,0]), np.mean(img[:,:,1]), np.mean(img[:,:,2]),
            np.mean(hsv[:,:,0]), np.mean(hsv[:,:,1]), np.mean(hsv[:,:,2])
        ]
        
        features.append(feature_vector)
    
    return np.array(features)

def main():
    """Main execution pipeline with error handling."""
    # Show simple UI
    ui_result = simple_ui()
    
    if ui_result == 'exit':
        return
    elif ui_result == 'gui':
        try:
            create_image_browser()
        except ImportError:
            print("❌ GUI libraries not available. Please install tkinter and PIL:")
            print("pip install pillow")
            print("(tkinter comes with Python)")
        except Exception as e:
            print(f"❌ Error opening GUI: {str(e)}")
        return
    elif isinstance(ui_result, tuple) and ui_result[0] == 'predict':
        predict_single_image(ui_result[1])
        return
    
    # Create directories and basic modules
    create_directories()
    create_basic_modules()
    
    try:
        # Try full pipeline first, fallback to simplified version
        simple_training_pipeline()
        
    except Exception as e:
        logger.error(f"Error in pipeline: {str(e)}")
        print("💡 Try installing missing dependencies or check your data structure.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProcess interrupted by user.")
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
