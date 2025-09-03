"""
Configuration file for Tomato Leaf Disease Detection System
"""

# Image processing parameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
CHANNELS = 3

# Model parameters
N_TREES = 150
MAX_DEPTH = None
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1
RANDOM_STATE = 42

# Data split parameters
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Feature extraction parameters
FEATURE_TYPES = ['color', 'texture', 'statistical']

# Color feature parameters
COLOR_BINS = 32  # Number of bins for color histograms

# Texture feature parameters
LBP_RADIUS = 3
LBP_N_POINTS = 24

# Cross-validation parameters
CV_FOLDS = 5

# File paths
DATA_DIR = "data"
TRAIN_DIR = "data/train"
TEST_DIR = "data/test"
RESULTS_DIR = "results"
MODELS_DIR = "models"

# Disease classes (will be auto-detected from folders)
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

# Performance thresholds
MIN_ACCURACY = 0.80
GOOD_ACCURACY = 0.85
EXCELLENT_ACCURACY = 0.90
