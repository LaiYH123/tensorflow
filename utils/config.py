"""
Configuration settings for tomato leaf disease detection system.
"""

import os

# Image processing settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Model settings
N_TREES = 150
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Feature extraction settings
FEATURE_TYPES = ['color', 'texture', 'statistical']

# Data paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
FEATURES_DIR = os.path.join(DATA_DIR, 'features')

# Results paths
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MODELS_DIR = os.path.join(RESULTS_DIR, 'models')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')
PREDICTIONS_DIR = os.path.join(RESULTS_DIR, 'predictions')
REPORTS_DIR = os.path.join(RESULTS_DIR, 'reports')

# Disease classes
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

# Model hyperparameters
RF_HYPERPARAMS = {
    'n_estimators': N_TREES,
    'max_depth': None,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

# Cross-validation settings
CV_FOLDS = 5

# Visualization settings
FIGSIZE = (12, 8)
DPI = 300
PLOT_STYLE = 'seaborn-v0_8'
