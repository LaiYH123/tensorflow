"""
Simple GUI for Tomato Leaf Disease Detection System
Using Tkinter for the user interface
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import os
import sys
import threading

# Add project modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing.image_preprocessing import preprocess_image
from features.feature_extraction import extract_all_features, combine_features
from models.random_forest_model import TomatoDiseaseClassifier
from config import FEATURE_TYPES

class TomatoDiseaseGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🍅 Tomato Leaf Disease Detection System")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        # Model variables
        self.classifier = None
        self.model_loaded = False
        self.current_image_path = None
        
        # Create GUI components
        self.create_widgets()
        
        # Load model on startup
        self.load_model()
    
    def create_widgets(self):
        """Create all GUI widgets"""
        
        # Title
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill='x', padx=10, pady=10)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(
            title_frame, 
            text="🍅 Tomato Leaf Disease Detection System",
            font=('Arial', 20, 'bold'),
            fg='white',
            bg='#2c3e50'
        )
        title_label.pack(expand=True)
        
        # Main content frame
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left panel for image
        left_frame = tk.Frame(main_frame, bg='#f0f0f0')
        left_frame.pack(side='left', fill='both', expand=True)
        
        # Image display
        self.image_frame = tk.Frame(left_frame, bg='white', relief='sunken', bd=2)
        self.image_frame.pack(fill='both', expand=True, pady=(0, 10))
        
        self.image_label = tk.Label(
            self.image_frame, 
            text="Click 'Select Image' to choose a tomato leaf image",
            bg='white',
            font=('Arial', 12),
            fg='gray'
        )
        self.image_label.pack(expand=True)
        
        # Buttons
        button_frame = tk.Frame(left_frame, bg='#f0f0f0')
        button_frame.pack(fill='x')
        
        self.select_btn = tk.Button(
            button_frame,
            text="📁 Select Image",
            command=self.select_image,
            font=('Arial', 12, 'bold'),
            bg='#3498db',
            fg='white',
            relief='flat',
            padx=20,
            pady=10
        )
        self.select_btn.pack(side='left', padx=(0, 10))
        
        self.predict_btn = tk.Button(
            button_frame,
            text="🔍 Analyze Disease",
            command=self.predict_disease,
            font=('Arial', 12, 'bold'),
            bg='#27ae60',
            fg='white',
            relief='flat',
            padx=20,
            pady=10,
            state='disabled'
        )
        self.predict_btn.pack(side='left')
        
        # Right panel for results
        right_frame = tk.Frame(main_frame, bg='#f0f0f0', width=350)
        right_frame.pack(side='right', fill='y', padx=(20, 0))
        right_frame.pack_propagate(False)
        
        # Results title
        results_title = tk.Label(
            right_frame,
            text="🎯 Analysis Results",
            font=('Arial', 16, 'bold'),
            bg='#f0f0f0'
        )
        results_title.pack(pady=(0, 10))
        
        # Results display
        self.results_frame = tk.Frame(right_frame, bg='white', relief='sunken', bd=2)
        self.results_frame.pack(fill='both', expand=True)
        
        # Scrollable results
        self.results_canvas = tk.Canvas(self.results_frame, bg='white')
        scrollbar = ttk.Scrollbar(self.results_frame, orient="vertical", command=self.results_canvas.yview)
        self.scrollable_frame = tk.Frame(self.results_canvas, bg='white')
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.results_canvas.configure(scrollregion=self.results_canvas.bbox("all"))
        )
        
        self.results_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.results_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.results_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Initial results message
        self.show_initial_message()
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready - Please select an image to analyze")
        
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            relief='sunken',
            anchor='w',
            bg='#ecf0f1',
            font=('Arial', 10)
        )
        status_bar.pack(side='bottom', fill='x')
        
    def show_initial_message(self):
        """Show initial message in results panel"""
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
            
        welcome_label = tk.Label(
            self.scrollable_frame,
            text="Welcome to the Tomato Disease\nDetection System!\n\n"
                 "Instructions:\n"
                 "1. Click 'Select Image' to choose\n   a tomato leaf photo\n"
                 "2. Click 'Analyze Disease' to get\n   the diagnosis\n"
                 "3. View detailed results here\n\n"
                 "Supported diseases:\n"
                 "• Bacterial Spot\n"
                 "• Early Blight\n"
                 "• Late Blight\n"
                 "• Leaf Mold\n"
                 "• Septoria Leaf Spot\n"
                 "• Spider Mites\n"
                 "• Target Spot\n"
                 "• Tomato Mosaic Virus\n"
                 "• Yellow Leaf Curl Virus\n"
                 "• Healthy Plants",
            font=('Arial', 10),
            bg='white',
            fg='#34495e',
            justify='left'
        )
        welcome_label.pack(padx=20, pady=20)
    
    def load_model(self):
        """Load the trained model"""
        model_path = "models/random_forest_20250902_231748.pkl"
        
        if os.path.exists(model_path):
            try:
                self.classifier = TomatoDiseaseClassifier()
                self.classifier.load_model(model_path)
                self.model_loaded = True
                self.status_var.set("Model loaded successfully - Ready for analysis")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {str(e)}")
                self.status_var.set("Error loading model")
        else:
            messagebox.showwarning(
                "Model Not Found", 
                "Trained model not found. Please run 'main.py' first to train the model."
            )
            self.status_var.set("Model not found - Please train the model first")
    
    def select_image(self):
        """Open file dialog to select image"""
        file_types = [
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("PNG files", "*.png"),
            ("All files", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Tomato Leaf Image",
            filetypes=file_types,
            initialdir="data/test"  # Start in test directory if it exists
        )
        
        if filename:
            self.current_image_path = filename
            self.display_image(filename)
            self.predict_btn.config(state='normal')
            self.status_var.set(f"Image selected: {os.path.basename(filename)}")
    
    def display_image(self, image_path):
        """Display selected image in the GUI"""
        try:
            # Open and resize image for display
            image = Image.open(image_path)
            
            # Calculate display size (max 400x400, maintain aspect ratio)
            display_size = (400, 400)
            image.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image)
            
            # Update image label
            self.image_label.configure(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image: {str(e)}")
    
    def predict_disease(self):
        """Predict disease for selected image"""
        if not self.model_loaded:
            messagebox.showerror("Error", "Model not loaded. Please restart and ensure model file exists.")
            return
            
        if not self.current_image_path:
            messagebox.showerror("Error", "Please select an image first.")
            return
        
        # Disable predict button during processing
        self.predict_btn.config(state='disabled')
        self.status_var.set("Analyzing image... Please wait")
        
        # Run prediction in separate thread to prevent UI freezing
        thread = threading.Thread(target=self._perform_prediction)
        thread.daemon = True
        thread.start()
    
    def _perform_prediction(self):
        """Perform the actual prediction (runs in separate thread)"""
        try:
            # Preprocess image
            image = preprocess_image(self.current_image_path)
            
            if image is None:
                self.root.after(0, lambda: messagebox.showerror("Error", "Failed to process image"))
                return
            
            # Extract features
            feature_dict = extract_all_features(image, FEATURE_TYPES)
            features = combine_features(feature_dict)
            
            # Make prediction
            predictions, probabilities = self.classifier.predict(features.reshape(1, -1))
            
            # Update GUI in main thread
            self.root.after(0, lambda: self._display_results(predictions[0], probabilities[0]))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Prediction failed: {str(e)}"))
        finally:
            # Re-enable predict button
            self.root.after(0, lambda: self.predict_btn.config(state='normal'))
            self.root.after(0, lambda: self.status_var.set("Analysis complete"))
    
    def _display_results(self, prediction, probabilities):
        """Display prediction results"""
        # Clear previous results
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        # Main prediction
        main_result_frame = tk.Frame(self.scrollable_frame, bg='#2ecc71', relief='raised', bd=2)
        main_result_frame.pack(fill='x', padx=10, pady=10)
        
        tk.Label(
            main_result_frame,
            text="🎯 DIAGNOSIS",
            font=('Arial', 14, 'bold'),
            bg='#2ecc71',
            fg='white'
        ).pack(pady=5)
        
        # Format disease name for display
        display_name = prediction.replace('Tomato___', '').replace('_', ' ')
        confidence = np.max(probabilities)
        
        tk.Label(
            main_result_frame,
            text=display_name,
            font=('Arial', 12, 'bold'),
            bg='#2ecc71',
            fg='white',
            wraplength=300
        ).pack(pady=2)
        
        tk.Label(
            main_result_frame,
            text=f"Confidence: {confidence:.1%}",
            font=('Arial', 11),
            bg='#2ecc71',
            fg='white'
        ).pack(pady=(0, 5))
        
        # Top predictions
        tk.Label(
            self.scrollable_frame,
            text="📊 All Possibilities:",
            font=('Arial', 12, 'bold'),
            bg='white'
        ).pack(pady=(10, 5))
        
        # Get class names and sort by probability
        class_names = self.classifier.label_encoder.classes_
        sorted_indices = np.argsort(probabilities)[::-1]
        
        for i, idx in enumerate(sorted_indices[:5]):  # Show top 5
            disease = class_names[idx].replace('Tomato___', '').replace('_', ' ')
            prob = probabilities[idx]
            
            # Color code based on probability
            if prob > 0.5:
                bg_color = '#e8f5e8'
                text_color = '#27ae60'
            elif prob > 0.2:
                bg_color = '#fff3cd'
                text_color = '#856404'
            else:
                bg_color = '#f8f9fa'
                text_color = '#6c757d'
            
            result_frame = tk.Frame(self.scrollable_frame, bg=bg_color, relief='solid', bd=1)
            result_frame.pack(fill='x', padx=10, pady=2)
            
            tk.Label(
                result_frame,
                text=f"{i+1}. {disease}",
                font=('Arial', 10, 'bold'),
                bg=bg_color,
                fg=text_color,
                anchor='w'
            ).pack(side='left', padx=10, pady=5)
            
            tk.Label(
                result_frame,
                text=f"{prob:.1%}",
                font=('Arial', 10),
                bg=bg_color,
                fg=text_color,
                anchor='e'
            ).pack(side='right', padx=10, pady=5)
        
        # Recommendation
        recommendation_frame = tk.Frame(self.scrollable_frame, bg='#3498db', relief='raised', bd=2)
        recommendation_frame.pack(fill='x', padx=10, pady=10)
        
        tk.Label(
            recommendation_frame,
            text="💡 RECOMMENDATION",
            font=('Arial', 12, 'bold'),
            bg='#3498db',
            fg='white'
        ).pack(pady=5)
        
        if 'healthy' in prediction.lower():
            recommendation_text = "Great! Your plant appears healthy.\nContinue regular care and monitoring."
        else:
            recommendation_text = "Disease detected. Consider:\n• Consulting agricultural expert\n• Appropriate treatment\n• Isolating affected plants"
        
        tk.Label(
            recommendation_frame,
            text=recommendation_text,
            font=('Arial', 10),
            bg='#3498db',
            fg='white',
            justify='left'
        ).pack(pady=(0, 5), padx=10)

def main():
    """Main function to run the GUI"""
    root = tk.Tk()
    app = TomatoDiseaseGUI(root)
    
    # Center window on screen
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")
    
    root.mainloop()

if __name__ == "__main__":
    main()
