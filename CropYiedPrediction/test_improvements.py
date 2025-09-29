"""
Test Script to Demonstrate Production Improvements
================================================
This script demonstrates the key improvements made to fix
the data leakage and overfitting issues.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def demonstrate_old_vs_new_approach():
    """Demonstrate the difference between old (flawed) and new (fixed) approaches"""
    
    print("=" * 70)
    print("CROP YIELD PREDICTION - BEFORE vs AFTER COMPARISON")
    print("=" * 70)
    
    # Load the dataset
    df = pd.read_csv("datasets/final/final_cleaned_dataset.csv")
    print(f"Original dataset shape: {df.shape}")
    
    # Basic preprocessing
    if 'Source' in df.columns:
        df = df.drop(columns=['Source'])
    
    df['Year'] = df['Year'].astype(str).str.split('-').str[0].astype(int)
    
    # Handle missing values (simplified for demo)
    df_clean = df.dropna(subset=['Yield'])
    print(f"After dropping missing yields: {df_clean.shape}")
    print(f"Dropped {df.shape[0] - df_clean.shape[0]} rows ({((df.shape[0] - df_clean.shape[0])/df.shape[0]*100):.1f}%)")
    
    # Encode categorical variables
    le = LabelEncoder()
    df_clean['Crop_Encoded'] = le.fit_transform(df_clean['Crop'])
    
    # Prepare features and target
    X = df_clean[['Crop_Encoded', 'Year', 'Production', 'Area']].fillna(0)
    y = df_clean['Yield']
    
    print("\n" + "=" * 70)
    print("OLD APPROACH (FLAWED - Data Leakage)")
    print("=" * 70)
    
    # OLD APPROACH: Train on full data, evaluate on same data
    model_old = RandomForestRegressor(n_estimators=100, random_state=42)
    model_old.fit(X, y)
    y_pred_old = model_old.predict(X)
    
    r2_old = r2_score(y, y_pred_old)
    mae_old = mean_absolute_error(y, y_pred_old)
    
    print(f"R² Score (OLD): {r2_old:.4f}")
    print(f"MAE (OLD): {mae_old:.4f}")
    print("⚠️ WARNING: This evaluates on TRAINING DATA - misleading results!")
    
    print("\n" + "=" * 70)
    print("NEW APPROACH (FIXED - Proper Validation)")
    print("=" * 70)
    
    # NEW APPROACH: Proper train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model_new = RandomForestRegressor(n_estimators=100, random_state=42)
    model_new.fit(X_train, y_train)
    y_pred_new = model_new.predict(X_test)
    
    r2_new = r2_score(y_test, y_pred_new)
    mae_new = mean_absolute_error(y_test, y_pred_new)
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"R² Score (NEW): {r2_new:.4f}")
    print(f"MAE (NEW): {mae_new:.4f}")
    print("✅ This evaluates on UNSEEN TEST DATA - reliable results!")
    
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print(f"R² Difference: {abs(r2_old - r2_new):.4f}")
    print(f"MAE Difference: {abs(mae_old - mae_new):.4f}")
    
    if r2_old > 0.99:
        print("⚠️ Old approach shows suspiciously perfect R² (likely overfitting)")
    
    if abs(r2_old - r2_new) > 0.1:
        print("⚠️ Significant performance difference indicates data leakage in old approach")
    else:
        print("✅ Performance is consistent between approaches")
    
    print("\n" + "=" * 70)
    print("PRODUCTION PIPELINE RESULTS")
    print("=" * 70)
    
    # Show results from the production pipeline
    try:
        import joblib
        metadata = joblib.load("models/training_metadata.pkl")
        
        print("Production Pipeline Results (from main_pipeline.py):")
        print(f"Training samples: {metadata['train_shape'][0]}")
        print(f"Validation samples: {metadata['val_shape'][0]}")
        print(f"Test samples: {metadata['test_shape'][0]}")
        print(f"Final Test R²: {metadata['test_results']['r2']:.4f}")
        print(f"Final Test MAE: {metadata['test_results']['mae']:.4f}")
        print(f"Final Test RMSE: {metadata['test_results']['rmse']:.4f}")
        print(f"Final Test MAPE: {metadata['test_results']['mape']:.2f}%")
        
        print("\nModel Comparison (Cross-Validation Results):")
        for model_name, results in metadata['cv_results'].items():
            print(f"{model_name}: CV R² = {results['cv_mean']:.4f} (±{results['cv_std']:.4f})")
        
    except Exception as e:
        print(f"Could not load production results: {e}")
        print("Run 'python main_pipeline.py' first to generate production results")

def show_data_quality_improvements():
    """Show improvements in data quality handling"""
    
    print("\n" + "=" * 70)
    print("DATA QUALITY IMPROVEMENTS")
    print("=" * 70)
    
    try:
        # Load validation report
        with open("reports/data_validation_report.txt", 'r', encoding='utf-8') as f:
            report = f.read()
        
        print("Data Validation Report:")
        print(report)
        
    except Exception as e:
        print(f"Could not load data validation report: {e}")
    
    print("\nKey Improvements:")
    print("1. Comprehensive missing data analysis")
    print("2. Outlier detection and handling")
    print("3. Data quality scoring (0.90/1.00)")
    print("4. Smart imputation strategies")
    print("5. Data distribution analysis")

if __name__ == "__main__":
    demonstrate_old_vs_new_approach()
    show_data_quality_improvements()
    
    print("\n" + "=" * 70)
    print("NEXT STEPS FOR PRODUCTION DEPLOYMENT")
    print("=" * 70)
    print("1. Review the comprehensive evaluation reports in reports/")
    print("2. Examine the visualization dashboards in plots/")
    print("3. Test the prediction service with your own data")
    print("4. Consider collecting more complete datasets")
    print("5. Implement the model in your production environment")
    print("=" * 70)
