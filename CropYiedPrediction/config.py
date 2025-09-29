"""
Production Configuration for Crop Yield Prediction
=================================================
Centralized configuration management for all model parameters,
data paths, and production settings.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import logging

@dataclass
class DataConfig:
    """Data-related configuration"""
    raw_data_dir: str = "datasets"
    processed_data_dir: str = "datasets/final"
    final_dataset: str = "datasets/final/final_cleaned_dataset.csv"
    
    # Data quality thresholds
    max_missing_percentage: float = 0.3  # Drop columns with >30% missing
    min_samples_per_crop: int = 10  # Minimum samples per crop type
    outlier_threshold: float = 3.0  # Z-score threshold for outliers

@dataclass
class ModelConfig:
    """Model training configuration"""
    test_size: float = 0.2
    validation_size: float = 0.2  # From training set
    random_state: int = 42
    cv_folds: int = 5
    
    # Model parameters
    models: Dict = None
    
    def __post_init__(self):
        if self.models is None:
            self.models = {
                'random_forest': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                },
                'gradient_boosting': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1, 0.15],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 0.9, 1.0]
                },
                'xgboost': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1, 0.15],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 0.9]
                }
            }

@dataclass
class EvaluationConfig:
    """Model evaluation configuration"""
    metrics: List[str] = None
    plot_types: List[str] = None
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ['mae', 'mse', 'rmse', 'r2', 'mape']
        if self.plot_types is None:
            self.plot_types = [
                'actual_vs_predicted',
                'residuals',
                'feature_importance',
                'learning_curves',
                'cross_validation_scores'
            ]

@dataclass
class ProductionConfig:
    """Production deployment configuration"""
    model_dir: str = "models"
    plots_dir: str = "plots"
    reports_dir: str = "reports"
    logs_dir: str = "logs"
    
    # Model artifacts
    best_model_path: str = "models/best_model.pkl"
    scaler_path: str = "models/scaler.pkl"
    encoder_path: str = "models/label_encoder.pkl"
    feature_selector_path: str = "models/feature_selector.pkl"
    
    # Performance thresholds
    min_r2_score: float = 0.7
    max_mae_threshold: float = 50.0  # Adjust based on your yield units

class Config:
    """Main configuration class"""
    
    def __init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.evaluation = EvaluationConfig()
        self.production = ProductionConfig()
        
        # Create necessary directories
        self._create_directories()
        
        # Setup logging
        self._setup_logging()
    
    def _create_directories(self):
        """Create necessary directories if they don't exist"""
        dirs = [
            self.production.model_dir,
            self.production.plots_dir,
            self.production.reports_dir,
            self.production.logs_dir,
            self.data.processed_data_dir
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
    
    def _setup_logging(self):
        """Setup logging configuration"""
        log_file = os.path.join(self.production.logs_dir, 'crop_yield_prediction.log')
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("Configuration initialized successfully")

# Global configuration instance
config = Config()
