"""
Random Forest model implementation for tomato leaf disease detection
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import os
from typing import Tuple, Dict, Any
from config import N_TREES, RANDOM_STATE, TEST_SIZE, CV_FOLDS, MODELS_DIR

class TomatoDiseaseClassifier:
    """
    Random Forest classifier for tomato disease detection
    """
    
    def __init__(self, n_trees: int = N_TREES, random_state: int = RANDOM_STATE):
        """
        Initialize the classifier
        
        Args:
            n_trees (int): Number of trees in the forest
            random_state (int): Random state for reproducibility
        """
        self.model = RandomForestClassifier(
            n_estimators=n_trees,
            random_state=random_state,
            n_jobs=-1  # Use all available cores
        )
        self.label_encoder = LabelEncoder()
        self.feature_importance_ = None
        self.is_trained = False
        
    def prepare_data(self, features: np.ndarray, labels: list) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features and encode labels
        
        Args:
            features (np.ndarray): Feature matrix
            labels (list): List of string labels
        
        Returns:
            tuple: (features, encoded_labels)
        """
        # Encode string labels to integers
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        return features, encoded_labels
    
    def split_data(self, features: np.ndarray, labels: np.ndarray, 
                   test_size: float = TEST_SIZE) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into training and testing sets
        
        Args:
            features (np.ndarray): Feature matrix
            labels (np.ndarray): Encoded labels
            test_size (float): Proportion of data for testing
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        return train_test_split(
            features, labels, 
            test_size=test_size, 
            random_state=RANDOM_STATE,
            stratify=labels  # Maintain class distribution
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, float]:
        """
        Train the Random Forest model
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
        
        Returns:
            dict: Training metrics
        """
        print("Training Random Forest model...")
        
        # Train the model
        self.model.fit(X_train, y_train)
        
        # Get feature importance
        self.feature_importance_ = self.model.feature_importances_
        
        # Perform cross-validation
        cv_scores = cross_val_score(
            self.model, X_train, y_train, 
            cv=CV_FOLDS, scoring='accuracy'
        )
        
        self.is_trained = True
        
        return {
            'cv_mean_accuracy': np.mean(cv_scores),
            'cv_std_accuracy': np.std(cv_scores),
            'cv_scores': cv_scores
        }
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the trained model
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
        
        Returns:
            dict: Evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Get class names for detailed report
        class_names = self.label_encoder.classes_
        
        # Classification report
        class_report = classification_report(
            y_test, y_pred, 
            target_names=class_names, 
            output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'class_names': class_names
        }
    
    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning using GridSearchCV
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
        
        Returns:
            dict: Best parameters and scores
        """
        print("Performing hyperparameter tuning...")
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [100, 150, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        # Perform grid search
        grid_search = GridSearchCV(
            RandomForestClassifier(random_state=RANDOM_STATE),
            param_grid,
            cv=3,  # Reduced CV folds for faster tuning
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        self.is_trained = True
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model and label encoder
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'feature_importance': self.feature_importance_
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model and label encoder
        
        Args:
            filepath (str): Path to the saved model
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.feature_importance_ = model_data['feature_importance']
        self.is_trained = True
        
        print(f"Model loaded from {filepath}")
    
    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on new data
        
        Args:
            features (np.ndarray): Feature matrix
        
        Returns:
            tuple: (predicted_classes, probabilities)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)
        
        # Convert predictions back to class names
        class_names = self.label_encoder.inverse_transform(predictions)
        
        return class_names, probabilities
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[int, float]:
        """
        Get top N most important features
        
        Args:
            top_n (int): Number of top features to return
        
        Returns:
            dict: Dictionary of feature indices and their importance scores
        """
        if self.feature_importance_ is None:
            raise ValueError("Model must be trained to get feature importance")
        
        # Get indices of top features
        top_indices = np.argsort(self.feature_importance_)[-top_n:][::-1]
        
        return {
            idx: self.feature_importance_[idx] 
            for idx in top_indices
        }
