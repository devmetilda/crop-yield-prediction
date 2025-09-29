"""
Production-Ready Crop Yield Prediction Pipeline
==============================================
Main execution script that orchestrates the complete ML pipeline
with proper data validation, train/test splits, and evaluation.

This script addresses all the issues identified:
1. Proper train/test/validation splits (no data leakage)
2. Comprehensive missing data analysis and handling
3. Cross-validation and hyperparameter tuning
4. Proper feature importance analysis
5. Production-ready evaluation and monitoring
"""

import sys
import traceback
from datetime import datetime

# Import our custom modules
from config import config
from ml_pipeline import CropYieldMLPipeline, ModelEvaluator
from visualization import ModelVisualizer
from data_validation import DataValidator

def main():
    """Main execution function"""
    start_time = datetime.now()
    config.logger.info("=" * 60)
    config.logger.info("STARTING CROP YIELD PREDICTION PIPELINE")
    config.logger.info("=" * 60)
    
    try:
        # Initialize pipeline
        pipeline = CropYieldMLPipeline()
        
        # Execute full pipeline
        results = pipeline.run_full_pipeline()
        
        # Create evaluator and visualizer
        evaluator = ModelEvaluator(pipeline)
        visualizer = ModelVisualizer(pipeline)
        
        # Generate comprehensive reports
        evaluator.generate_comprehensive_report()
        
        # Create visualizations
        visualizer.create_evaluation_dashboard()
        visualizer.create_feature_analysis_plots()
        visualizer.create_production_monitoring_plots()
        visualizer.save_individual_plots()
        
        # Log final summary
        end_time = datetime.now()
        duration = end_time - start_time
        
        config.logger.info("=" * 60)
        config.logger.info("PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
        config.logger.info("=" * 60)
        config.logger.info(f"Total execution time: {duration}")
        config.logger.info(f"Final test R² score: {results['test_results']['metrics']['r2']:.4f}")
        config.logger.info(f"Final test MAE: {results['test_results']['metrics']['mae']:.4f}")
        
        # Performance validation
        test_r2 = results['test_results']['metrics']['r2']
        test_mae = results['test_results']['metrics']['mae']
        
        if test_r2 >= config.production.min_r2_score:
            config.logger.info("Model meets R² performance threshold")
        else:
            config.logger.warning(f"Model R² ({test_r2:.4f}) below threshold ({config.production.min_r2_score})")

        if test_mae <= config.production.max_mae_threshold:
            config.logger.info("Model meets MAE performance threshold")
        else:
            config.logger.warning(f"Model MAE ({test_mae:.4f}) above threshold ({config.production.max_mae_threshold})")

        # Check for overfitting
        cv_scores = [results['model_results'][model]['cv_mean'] for model in results['model_results']]
        best_cv_score = max(cv_scores)

        if abs(test_r2 - best_cv_score) > 0.1:
            config.logger.warning("Significant difference between CV and test performance - possible overfitting")
        else:
            config.logger.info("Model shows consistent performance across CV and test sets")
        
        return results
        
    except Exception as e:
        config.logger.error(f"Pipeline execution failed: {str(e)}")
        config.logger.error(f"Traceback: {traceback.format_exc()}")
        raise

def validate_environment():
    """Validate that all required dependencies and data are available"""
    config.logger.info("Validating environment...")
    
    # Check if data file exists
    import os
    if not os.path.exists(config.data.final_dataset):
        config.logger.error(f"Dataset not found at {config.data.final_dataset}")
        return False
    
    # Check required packages
    required_packages = [
        'pandas', 'numpy', 'sklearn', 'matplotlib',
        'seaborn', 'xgboost', 'joblib'
    ]

    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        config.logger.error(f"Missing required packages: {missing_packages}")
        return False
    
    config.logger.info("Environment validation passed")
    return True

if __name__ == "__main__":
    # Validate environment first
    if not validate_environment():
        sys.exit(1)
    
    # Run main pipeline
    try:
        results = main()
        print("\n" + "=" * 60)
        print("PIPELINE EXECUTION SUMMARY")
        print("=" * 60)
        print(f"Pipeline completed successfully!")
        print(f"Final Test R² Score: {results['test_results']['metrics']['r2']:.4f}")
        print(f"Final Test MAE: {results['test_results']['metrics']['mae']:.4f}")
        print(f"Reports saved in: {config.production.reports_dir}/")
        print(f"Plots saved in: {config.production.plots_dir}/")
        print(f"Model artifacts saved in: {config.production.model_dir}/")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nPipeline execution failed: {str(e)}")
        sys.exit(1)
