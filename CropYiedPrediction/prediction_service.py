"""
Production Prediction Service for Crop Yield Prediction
======================================================
Service class for making predictions with trained models,
including input validation, preprocessing, and confidence intervals.
"""

import pandas as pd
import numpy as np
import joblib
import os
from typing import Dict, List, Union, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from config import config

class CropYieldPredictor:
    """Production-ready prediction service"""
    
    def __init__(self, model_dir: str = None):
        """
        Initialize the predictor with trained model artifacts
        
        Args:
            model_dir: Directory containing model artifacts
        """
        self.model_dir = model_dir or config.production.model_dir
        self.logger = config.logger
        
        # Model artifacts
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.feature_info = None
        self.metadata = None
        
        # Load model artifacts
        self._load_model_artifacts()
    
    def _load_model_artifacts(self) -> None:
        """Load all trained model artifacts"""
        try:
            # Load model
            model_path = os.path.join(self.model_dir, "best_model.pkl")
            if os.path.exists(model_path):
                self.model = joblib.load(model_path)
                self.logger.info("✅ Model loaded successfully")
            else:
                raise FileNotFoundError(f"Model not found at {model_path}")
            
            # Load scaler
            scaler_path = os.path.join(self.model_dir, "scaler.pkl")
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                self.logger.info("✅ Scaler loaded successfully")
            
            # Load label encoder
            encoder_path = os.path.join(self.model_dir, "label_encoder.pkl")
            if os.path.exists(encoder_path):
                self.label_encoder = joblib.load(encoder_path)
                self.logger.info("✅ Label encoder loaded successfully")
            
            # Load feature info
            feature_info_path = os.path.join(self.model_dir, "feature_info.pkl")
            if os.path.exists(feature_info_path):
                self.feature_info = joblib.load(feature_info_path)
                self.logger.info("✅ Feature info loaded successfully")
            
            # Load training metadata
            metadata_path = os.path.join(self.model_dir, "training_metadata.pkl")
            if os.path.exists(metadata_path):
                self.metadata = joblib.load(metadata_path)
                self.logger.info("✅ Training metadata loaded successfully")
                
        except Exception as e:
            self.logger.error(f"Failed to load model artifacts: {str(e)}")
            raise
    
    def predict_single(self, crop: str, year: int, production: float, area: float) -> Dict:
        """
        Make prediction for a single crop sample
        
        Args:
            crop: Crop name
            year: Year
            production: Production value
            area: Area value
            
        Returns:
            Dictionary with prediction and confidence information
        """
        # Create input dataframe
        input_data = pd.DataFrame({
            'Crop': [crop],
            'Year': [year],
            'Production': [production],
            'Area': [area]
        })
        
        return self.predict_batch(input_data)[0]
    
    def predict_batch(self, input_df: pd.DataFrame) -> List[Dict]:
        """
        Make predictions for multiple samples
        
        Args:
            input_df: DataFrame with columns [Crop, Year, Production, Area]
            
        Returns:
            List of prediction dictionaries
        """
        try:
            # Validate input
            self._validate_input(input_df)
            
            # Preprocess input
            processed_df = self._preprocess_input(input_df)
            
            # Make predictions
            predictions = self.model.predict(processed_df)
            
            # Calculate confidence intervals (simplified)
            confidence_intervals = self._calculate_confidence_intervals(processed_df, predictions)
            
            # Format results
            results = []
            for i, (_, row) in enumerate(input_df.iterrows()):
                result = {
                    'input': {
                        'crop': row['Crop'],
                        'year': row['Year'],
                        'production': row['Production'],
                        'area': row['Area']
                    },
                    'prediction': {
                        'yield': float(predictions[i]),
                        'confidence_lower': float(confidence_intervals[i][0]),
                        'confidence_upper': float(confidence_intervals[i][1])
                    },
                    'metadata': {
                        'model_type': type(self.model).__name__,
                        'prediction_timestamp': pd.Timestamp.now().isoformat()
                    }
                }
                results.append(result)
            
            self.logger.info(f"Successfully made {len(results)} predictions")
            return results
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {str(e)}")
            raise
    
    def _validate_input(self, input_df: pd.DataFrame) -> None:
        """Validate input data format and values"""
        required_columns = ['Crop', 'Year', 'Production', 'Area']
        
        # Check required columns
        missing_cols = [col for col in required_columns if col not in input_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Check for missing values
        if input_df[required_columns].isnull().any().any():
            raise ValueError("Input data contains missing values")
        
        # Validate data types and ranges
        if not pd.api.types.is_numeric_dtype(input_df['Year']):
            raise ValueError("Year must be numeric")
        
        if not pd.api.types.is_numeric_dtype(input_df['Production']):
            raise ValueError("Production must be numeric")
        
        if not pd.api.types.is_numeric_dtype(input_df['Area']):
            raise ValueError("Area must be numeric")
        
        # Check for reasonable ranges
        current_year = pd.Timestamp.now().year
        if (input_df['Year'] < 1900).any() or (input_df['Year'] > current_year + 5).any():
            raise ValueError(f"Year values should be between 1900 and {current_year + 5}")
        
        if (input_df['Production'] < 0).any():
            raise ValueError("Production values cannot be negative")
        
        if (input_df['Area'] <= 0).any():
            raise ValueError("Area values must be positive")
        
        # Check if crops are known
        if self.label_encoder:
            unknown_crops = set(input_df['Crop']) - set(self.label_encoder.classes_)
            if unknown_crops:
                self.logger.warning(f"Unknown crops detected: {unknown_crops}")
                # For unknown crops, we'll use the most common crop as fallback
    
    def _preprocess_input(self, input_df: pd.DataFrame) -> np.ndarray:
        """Preprocess input data to match training format"""
        processed_df = input_df.copy()
        
        # Handle unknown crops
        if self.label_encoder:
            unknown_mask = ~processed_df['Crop'].isin(self.label_encoder.classes_)
            if unknown_mask.any():
                # Use most common crop as fallback
                most_common_crop = self.label_encoder.classes_[0]  # Assuming first is most common
                processed_df.loc[unknown_mask, 'Crop'] = most_common_crop
                self.logger.warning(f"Replaced {unknown_mask.sum()} unknown crops with {most_common_crop}")
            
            # Encode crops
            processed_df['Crop_Encoded'] = self.label_encoder.transform(processed_df['Crop'])
            processed_df = processed_df.drop(columns=['Crop'])
        
        # Ensure feature order matches training
        if self.feature_info and 'feature_names' in self.feature_info:
            expected_features = self.feature_info['feature_names']
            
            # Reorder columns to match training
            processed_df = processed_df.reindex(columns=expected_features, fill_value=0)
        
        # Scale features
        if self.scaler:
            processed_array = self.scaler.transform(processed_df)
        else:
            processed_array = processed_df.values
        
        return processed_array
    
    def _calculate_confidence_intervals(self, X: np.ndarray, predictions: np.ndarray) -> List[Tuple[float, float]]:
        """
        Calculate confidence intervals for predictions
        
        This is a simplified approach. In production, you might want to use
        more sophisticated methods like quantile regression or ensemble uncertainty.
        """
        if self.metadata and 'test_results' in self.metadata:
            # Use test set residual standard deviation as uncertainty estimate
            test_mae = self.metadata['test_results']['mae']
            
            # Simple confidence interval: prediction ± 1.96 * MAE
            margin = 1.96 * test_mae
            
            confidence_intervals = [
                (pred - margin, pred + margin) for pred in predictions
            ]
            
            return confidence_intervals
        else:
            # Fallback: use 10% of prediction as uncertainty
            margin = 0.1 * np.abs(predictions)
            return [(pred - m, pred + m) for pred, m in zip(predictions, margin)]
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        info = {
            'model_type': type(self.model).__name__ if self.model else None,
            'feature_count': len(self.feature_info['feature_names']) if self.feature_info else None,
            'training_samples': None,
            'performance_metrics': None
        }
        
        if self.metadata:
            if 'train_shape' in self.metadata:
                info['training_samples'] = self.metadata['train_shape'][0]
            if 'test_results' in self.metadata:
                info['performance_metrics'] = self.metadata['test_results']
        
        return info
    
    def validate_prediction_quality(self, predictions: List[Dict]) -> Dict:
        """Validate the quality of predictions"""
        yields = [p['prediction']['yield'] for p in predictions]
        
        validation_results = {
            'prediction_count': len(predictions),
            'yield_range': {
                'min': float(np.min(yields)),
                'max': float(np.max(yields)),
                'mean': float(np.mean(yields)),
                'std': float(np.std(yields))
            },
            'quality_flags': []
        }
        
        # Check for unrealistic predictions
        if any(y < 0 for y in yields):
            validation_results['quality_flags'].append('negative_predictions')
        
        if any(y > 1000 for y in yields):  # Adjust threshold based on your domain
            validation_results['quality_flags'].append('extremely_high_predictions')
        
        # Check prediction variance
        if np.std(yields) < 0.1:
            validation_results['quality_flags'].append('low_prediction_variance')
        
        return validation_results

# Example usage and testing
def test_prediction_service():
    """Test the prediction service with sample data"""
    try:
        predictor = CropYieldPredictor()
        
        # Test single prediction
        result = predictor.predict_single(
            crop="Rice",
            year=2023,
            production=150.0,
            area=120.0
        )
        
        print("Single Prediction Test:")
        print(f"Predicted Yield: {result['prediction']['yield']:.2f}")
        print(f"Confidence Interval: [{result['prediction']['confidence_lower']:.2f}, {result['prediction']['confidence_upper']:.2f}]")
        
        # Test batch prediction
        test_data = pd.DataFrame({
            'Crop': ['Rice', 'Wheat', 'Maize'],
            'Year': [2023, 2023, 2023],
            'Production': [150.0, 130.0, 180.0],
            'Area': [120.0, 110.0, 140.0]
        })
        
        batch_results = predictor.predict_batch(test_data)
        
        print("\nBatch Prediction Test:")
        for i, result in enumerate(batch_results):
            print(f"Sample {i+1}: {result['input']['crop']} -> Yield: {result['prediction']['yield']:.2f}")
        
        # Model info
        model_info = predictor.get_model_info()
        print(f"\nModel Info: {model_info}")
        
        return True
        
    except Exception as e:
        print(f"Prediction service test failed: {str(e)}")
        return False

if __name__ == "__main__":
    test_prediction_service()
