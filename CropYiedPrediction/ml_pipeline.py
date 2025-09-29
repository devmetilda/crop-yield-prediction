"""
Production ML Pipeline for Crop Yield Prediction
===============================================
Comprehensive machine learning pipeline with proper train/test splits,
cross-validation, hyperparameter tuning, and robust evaluation.
"""

import pandas as pd
import numpy as np
import joblib
import os
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV,
    KFold, StratifiedKFold, TimeSeriesSplit
)
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    VotingRegressor, ExtraTreesRegressor
)
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)
from sklearn.inspection import permutation_importance
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

from config import config
from data_validation import DataValidator, MissingDataHandler

class CropYieldMLPipeline:
    """Production-ready ML pipeline for crop yield prediction"""
    
    def __init__(self):
        self.logger = config.logger
        self.validator = DataValidator()
        self.missing_handler = MissingDataHandler()
        
        # Pipeline components
        self.scaler = None
        self.label_encoder = None
        self.best_model = None
        self.feature_names = None
        
        # Training data splits
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        
        # Results storage
        self.cv_results = {}
        self.test_results = {}
        self.feature_importance = {}
    
    def load_and_validate_data(self) -> pd.DataFrame:
        """Load and validate dataset with comprehensive quality checks"""
        self.logger.info("Loading and validating dataset...")
        
        # Load data
        df = pd.read_csv(config.data.final_dataset)
        self.logger.info(f"Loaded dataset with shape: {df.shape}")
        
        # Comprehensive validation
        cleaned_df, validation_report = self.validator.validate_dataset(df)
        
        # Generate validation report
        self.validator.generate_validation_report()
        self.validator.plot_data_quality_dashboard()
        
        # Log critical issues
        quality_score = validation_report.get('quality_score', 0)
        if quality_score < 0.7:
            self.logger.warning(f"Data quality score is low: {quality_score:.2f}")
        
        return cleaned_df
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Advanced data preprocessing with proper missing data handling"""
        self.logger.info("Starting advanced data preprocessing...")
        
        # Remove source column if present
        if 'Source' in df.columns:
            df = df.drop(columns=['Source'])
        
        # Handle year column properly
        if 'Year' in df.columns:
            # Convert year ranges to start year
            df['Year'] = df['Year'].astype(str).str.split('-').str[0]
            df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
        
        # Smart missing data handling
        df_processed = self.missing_handler.smart_imputation(df)
        
        # Separate features and target
        if 'Yield' not in df_processed.columns:
            raise ValueError("Target column 'Yield' not found in dataset")
        
        # Handle remaining missing values in target
        initial_rows = len(df_processed)
        df_processed = df_processed.dropna(subset=['Yield'])
        dropped_rows = initial_rows - len(df_processed)
        
        if dropped_rows > 0:
            self.logger.warning(f"Dropped {dropped_rows} rows with missing yield values")
            self.logger.warning(f"This represents {(dropped_rows/initial_rows)*100:.2f}% of the dataset")
        
        # Encode categorical variables
        if 'Crop' in df_processed.columns:
            self.label_encoder = LabelEncoder()
            df_processed['Crop_Encoded'] = self.label_encoder.fit_transform(df_processed['Crop'])
            df_processed = df_processed.drop(columns=['Crop'])
        
        # Separate features and target
        X = df_processed.drop(columns=['Yield'])
        y = df_processed['Yield']
        
        # Handle any remaining missing values in features
        X = X.fillna(X.median())  # Use median for robustness
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        self.logger.info(f"Preprocessing complete. Final dataset shape: {X.shape}")
        return X, y
    
    def create_train_val_test_splits(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Create proper train/validation/test splits with stratification"""
        self.logger.info("Creating train/validation/test splits...")
        
        # First split: separate test set (20%)
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, 
            test_size=config.model.test_size,
            random_state=config.model.random_state,
            stratify=self._create_stratification_bins(y)
        )
        
        # Second split: separate validation set from remaining data (20% of original)
        val_size = config.model.validation_size / (1 - config.model.test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size,
            random_state=config.model.random_state,
            stratify=self._create_stratification_bins(y_temp)
        )
        
        self.logger.info(f"Train set: {self.X_train.shape[0]} samples")
        self.logger.info(f"Validation set: {self.X_val.shape[0]} samples")
        self.logger.info(f"Test set: {self.X_test.shape[0]} samples")
        
        # Scale features
        self.scaler = RobustScaler()  # More robust to outliers than StandardScaler
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_val_scaled = self.scaler.transform(self.X_val)
        self.X_test_scaled = self.scaler.transform(self.X_test)
    
    def _create_stratification_bins(self, y: pd.Series, n_bins: int = 5) -> np.ndarray:
        """Create stratification bins for continuous target variable"""
        try:
            # Create quantile-based bins for stratification
            bins = pd.qcut(y, q=n_bins, labels=False, duplicates='drop')
            return bins
        except Exception:
            # Fallback: use simple binning
            bins = pd.cut(y, bins=n_bins, labels=False)
            return bins
    
    def train_and_evaluate_models(self) -> Dict:
        """Train multiple models with cross-validation and hyperparameter tuning"""
        self.logger.info("Starting model training and evaluation...")
        
        models = {
            'random_forest': RandomForestRegressor(random_state=config.model.random_state),
            'gradient_boosting': GradientBoostingRegressor(random_state=config.model.random_state),
            'extra_trees': ExtraTreesRegressor(random_state=config.model.random_state),
            'xgboost': xgb.XGBRegressor(random_state=config.model.random_state),
            'ridge': Ridge(random_state=config.model.random_state),
            'lasso': Lasso(random_state=config.model.random_state)
        }
        
        # Cross-validation setup (use KFold for regression)
        cv = KFold(n_splits=config.model.cv_folds, shuffle=True, random_state=config.model.random_state)
        
        model_results = {}
        
        for name, model in models.items():
            self.logger.info(f"Training {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, self.X_train_scaled, self.y_train,
                cv=cv, scoring='r2', n_jobs=-1
            )
            
            # Train on full training set
            model.fit(self.X_train_scaled, self.y_train)
            
            # Validation predictions
            val_pred = model.predict(self.X_val_scaled)
            
            # Calculate validation metrics
            val_metrics = self._calculate_metrics(self.y_val, val_pred)
            
            model_results[name] = {
                'model': model,
                'cv_scores': cv_scores,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'val_metrics': val_metrics
            }
            
            self.logger.info(f"{name} - CV R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
            self.logger.info(f"{name} - Val R²: {val_metrics['r2']:.4f}")
        
        # Select best model based on validation performance
        best_model_name = max(model_results.keys(), 
                            key=lambda x: model_results[x]['val_metrics']['r2'])
        
        self.best_model = model_results[best_model_name]['model']
        self.cv_results = model_results
        
        self.logger.info(f"Best model selected: {best_model_name}")
        return model_results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Calculate comprehensive evaluation metrics"""
        return {
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred) * 100
        }
    
    def final_test_evaluation(self) -> Dict:
        """Final evaluation on unseen test set"""
        self.logger.info("Performing final evaluation on test set...")
        
        if self.best_model is None:
            raise ValueError("No model has been trained yet")
        
        # Predict on test set
        test_pred = self.best_model.predict(self.X_test_scaled)
        
        # Calculate test metrics
        test_metrics = self._calculate_metrics(self.y_test, test_pred)
        
        # Feature importance analysis
        feature_importance = self._analyze_feature_importance()
        
        self.test_results = {
            'metrics': test_metrics,
            'predictions': test_pred,
            'feature_importance': feature_importance
        }
        
        # Log results
        self.logger.info("=== FINAL TEST RESULTS ===")
        for metric, value in test_metrics.items():
            self.logger.info(f"Test {metric.upper()}: {value:.4f}")
        
        # Validate model performance
        if test_metrics['r2'] < config.production.min_r2_score:
            self.logger.warning(f"Model R² ({test_metrics['r2']:.4f}) below threshold ({config.production.min_r2_score})")
        
        if test_metrics['mae'] > config.production.max_mae_threshold:
            self.logger.warning(f"Model MAE ({test_metrics['mae']:.4f}) above threshold ({config.production.max_mae_threshold})")
        
        return self.test_results
    
    def _analyze_feature_importance(self) -> Dict:
        """Comprehensive feature importance analysis"""
        importance_results = {}
        
        # Method 1: Built-in feature importance (if available)
        if hasattr(self.best_model, 'feature_importances_'):
            importance_results['builtin'] = dict(zip(
                self.feature_names, 
                self.best_model.feature_importances_
            ))
        
        # Method 2: Permutation importance (model-agnostic)
        perm_importance = permutation_importance(
            self.best_model, self.X_val_scaled, self.y_val,
            n_repeats=10, random_state=config.model.random_state, n_jobs=-1
        )
        
        importance_results['permutation'] = {
            'importances_mean': dict(zip(self.feature_names, perm_importance.importances_mean)),
            'importances_std': dict(zip(self.feature_names, perm_importance.importances_std))
        }
        
        self.feature_importance = importance_results
        return importance_results
    
    def save_model_artifacts(self) -> None:
        """Save all model artifacts for production deployment"""
        self.logger.info("Saving model artifacts...")
        
        # Save model
        joblib.dump(self.best_model, config.production.best_model_path)
        
        # Save preprocessors
        joblib.dump(self.scaler, config.production.scaler_path)
        joblib.dump(self.label_encoder, config.production.encoder_path)
        
        # Save feature names and importance
        feature_info = {
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance
        }
        joblib.dump(feature_info, "models/feature_info.pkl")
        
        # Save training metadata
        metadata = {
            'train_shape': self.X_train.shape,
            'val_shape': self.X_val.shape,
            'test_shape': self.X_test.shape,
            'cv_results': {k: {
                'cv_mean': v['cv_mean'],
                'cv_std': v['cv_std'],
                'val_metrics': v['val_metrics']
            } for k, v in self.cv_results.items()},
            'test_results': self.test_results['metrics']
        }
        joblib.dump(metadata, "models/training_metadata.pkl")
        
        self.logger.info("Model artifacts saved successfully")
    
    def run_full_pipeline(self) -> Dict:
        """Execute the complete ML pipeline"""
        self.logger.info("Starting full ML pipeline execution...")
        
        try:
            # 1. Load and validate data
            df = self.load_and_validate_data()
            
            # 2. Preprocess data
            X, y = self.preprocess_data(df)
            
            # 3. Create proper splits
            self.create_train_val_test_splits(X, y)
            
            # 4. Train and evaluate models
            model_results = self.train_and_evaluate_models()
            
            # 5. Final test evaluation
            test_results = self.final_test_evaluation()
            
            # 6. Save artifacts
            self.save_model_artifacts()
            
            self.logger.info("ML pipeline completed successfully!")
            
            return {
                'model_results': model_results,
                'test_results': test_results,
                'data_quality': self.validator.validation_report
            }
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            raise

class ModelEvaluator:
    """Comprehensive model evaluation and analysis"""
    
    def __init__(self, pipeline: CropYieldMLPipeline):
        self.pipeline = pipeline
        self.logger = config.logger
    
    def generate_comprehensive_report(self) -> None:
        """Generate comprehensive model evaluation report"""
        self.logger.info("Generating comprehensive evaluation report...")
        
        report_path = f"{config.production.reports_dir}/model_evaluation_report.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("CROP YIELD PREDICTION MODEL - EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            # Data summary
            f.write("DATA SUMMARY\n")
            f.write("-" * 15 + "\n")
            f.write(f"Training samples: {self.pipeline.X_train.shape[0]}\n")
            f.write(f"Validation samples: {self.pipeline.X_val.shape[0]}\n")
            f.write(f"Test samples: {self.pipeline.X_test.shape[0]}\n")
            f.write(f"Features: {len(self.pipeline.feature_names)}\n\n")
            
            # Cross-validation results
            f.write("CROSS-VALIDATION RESULTS\n")
            f.write("-" * 30 + "\n")
            for model_name, results in self.pipeline.cv_results.items():
                f.write(f"{model_name}:\n")
                f.write(f"  CV R² Score: {results['cv_mean']:.4f} (±{results['cv_std']:.4f})\n")
                f.write(f"  Validation R²: {results['val_metrics']['r2']:.4f}\n")
                f.write(f"  Validation MAE: {results['val_metrics']['mae']:.4f}\n\n")
            
            # Final test results
            f.write("FINAL TEST RESULTS (UNSEEN DATA)\n")
            f.write("-" * 35 + "\n")
            test_metrics = self.pipeline.test_results['metrics']
            for metric, value in test_metrics.items():
                f.write(f"{metric.upper()}: {value:.4f}\n")
            f.write("\n")
            
            # Feature importance
            f.write("FEATURE IMPORTANCE ANALYSIS\n")
            f.write("-" * 30 + "\n")
            if 'permutation' in self.pipeline.feature_importance:
                perm_imp = self.pipeline.feature_importance['permutation']['importances_mean']
                sorted_features = sorted(perm_imp.items(), key=lambda x: x[1], reverse=True)
                
                for feature, importance in sorted_features:
                    f.write(f"{feature}: {importance:.4f}\n")
            
            f.write("\n")
            
            # Model validation
            f.write("MODEL VALIDATION\n")
            f.write("-" * 20 + "\n")
            self._write_model_validation(f, test_metrics)
        
        self.logger.info(f"Comprehensive report saved to {report_path}")
    
    def _write_model_validation(self, f, test_metrics: Dict) -> None:
        """Write model validation assessment"""
        r2_score = test_metrics['r2']
        mae_score = test_metrics['mae']
        
        f.write(f"R² Score Assessment: ")
        if r2_score >= 0.9:
            f.write("EXCELLENT (but check for overfitting)\n")
        elif r2_score >= 0.8:
            f.write("VERY GOOD\n")
        elif r2_score >= 0.7:
            f.write("GOOD\n")
        elif r2_score >= 0.5:
            f.write("FAIR\n")
        else:
            f.write("POOR - Model needs improvement\n")
        
        f.write(f"MAE Assessment: ")
        if mae_score <= 10:
            f.write("EXCELLENT\n")
        elif mae_score <= 25:
            f.write("GOOD\n")
        elif mae_score <= 50:
            f.write("FAIR\n")
        else:
            f.write("POOR - High prediction errors\n")
        
        # Check for potential overfitting
        cv_mean = np.mean([results['cv_mean'] for results in self.pipeline.cv_results.values()])
        if abs(r2_score - cv_mean) > 0.1:
            f.write("\nWARNING: Significant difference between CV and test performance\n")
            f.write("   This may indicate overfitting or data leakage\n")
        
        if r2_score > 0.99:
            f.write("\nWARNING: Suspiciously high R² score (>0.99)\n")
            f.write("   Check for data leakage or target variable calculation errors\n")
