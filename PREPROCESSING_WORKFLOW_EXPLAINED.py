"""
ADVANCED PREPROCESSING WORKFLOW EXPLANATION
==========================================

This explains exactly how the advanced preprocessing flows through main_advanced.py

STEP-BY-STEP PROCESS:
====================

1. INITIALIZATION
------------------
main_advanced.py starts → Creates AdvancedPreprocessing() object

2. IMAGE LOADING WITH PREPROCESSING  
-----------------------------------
For each image in dataset:
  a) Load raw image from disk
  b) Apply advanced_prep.preprocess_with_segmentation():
     - Loads image with OpenCV
     - Converts BGR→RGB  
     - Resizes to 224×224
     - Applies segmentation (GrabCut/Watershed/K-means)
     - Returns preprocessed image array
  
  c) Optional augmentation (30% chance):
     - advanced_prep.advanced_augmentation()
     - Applies rotation, zoom, brightness, noise, etc.

3. FEATURE EXTRACTION
---------------------
extract_features_from_images() processes all preprocessed images:
  - Extracts color features (RGB/HSV histograms)  
  - Extracts texture features (LBP patterns)
  - Extracts statistical features (mean, std, skew)
  - Results in 245-dimensional feature vector per image

4. FEATURE SELECTION  
--------------------
advanced_prep.feature_selection_mutual_info():
  - Ranks all 245 features by mutual information with labels
  - Selects top 100 most informative features
  - Reduces dimensionality by 59.2%

5. CROSS-VALIDATION
-------------------
advanced_prep.stratified_cross_validation():
  - Splits data maintaining class balance
  - Trains Random Forest on each fold
  - Reports detailed performance metrics

6. FINAL MODEL TRAINING & TESTING
----------------------------------
  - Trains final Random Forest with selected features
  - Tests on separate test set
  - Saves model and generates reports

KEY DIFFERENCES BETWEEN SYSTEMS:
================================

BASIC SYSTEM (main.py):
----------------------
Raw Image → Basic Resize → All 245 Features → Random Forest
✓ Fast processing
✓ High accuracy (94.72%)
✓ Simple pipeline

ADVANCED SYSTEM (main_advanced.py):  
----------------------------------
Raw Image → Segmentation → Augmentation → Feature Selection → Random Forest
✓ Advanced computer vision techniques
✓ Demonstrates preprocessing skills
✓ Feature dimensionality reduction
✓ Comprehensive validation
✗ Slower processing
✗ Lower accuracy (70%) due to aggressive preprocessing

WHICH TO USE WHEN:
==================

USE BASIC SYSTEM (main.py) FOR:
- Production deployment
- Best accuracy requirements
- Fast processing needs
- Simple demonstration

USE ADVANCED SYSTEM (main_advanced.py) FOR:
- Academic projects requiring advanced techniques
- Demonstrating computer vision skills  
- Feature engineering showcases
- Research and experimentation

USE DEMO SCRIPT FOR:
- Learning how preprocessing works
- Generating visualization plots
- Understanding each processing step
- Presentations and tutorials

COMMAND TO RUN:
===============

Basic System:
$ python main.py

Advanced System:  
$ python main_advanced.py

Demo/Tutorial:
$ python demo_advanced_preprocessing.py

GUI Interface:
$ python gui_app.py
"""

print(__doc__)
