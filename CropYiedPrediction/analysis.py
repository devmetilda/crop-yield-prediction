"""
DEPRECATED: Model Analysis Script - REPLACED BY PRODUCTION PIPELINE
================================================================

⚠️ CRITICAL ISSUES WITH THIS SCRIPT:
1. EVALUATES ON FULL DATASET (INCLUDING TRAINING DATA) - DATA LEAKAGE!
2. This leads to artificially perfect R² = 1.00 scores
3. No proper train/test split for evaluation
4. Results are not representative of real-world performance

Please use the new production pipeline instead:
- Run: python main_pipeline.py
- This provides proper train/test splits and unbiased evaluation

This file is kept for reference only.
"""

print("=" * 70)
print("⚠️ DEPRECATED ANALYSIS SCRIPT - DATA LEAKAGE DETECTED")
print("=" * 70)
print("This script evaluates the model on the SAME data it was trained on!")
print("This causes artificially perfect R² = 1.00 scores.")
print("")
print("Critical Issues:")
print("1. No train/test split for evaluation")
print("2. Model sees the same data during training AND evaluation")
print("3. Results are misleading and not production-ready")
print("")
print("✅ Solution: Use the new production pipeline:")
print("   python main_pipeline.py")
print("")
print("The new pipeline provides:")
print("- Proper train/validation/test splits")
print("- Cross-validation")
print("- Unbiased performance evaluation")
print("- Comprehensive analysis and reporting")
print("=" * 70)

import sys
sys.exit(1)

# ======================
# 1. Load Data and Model
# ======================
data = pd.read_csv("datasets/final/final_cleaned_dataset.csv")
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# Preprocess dataset like in training
if 'Source' in data.columns:
    data = data.drop(columns=['Source'])

data['Year'] = data['Year'].astype(str).str.split('-').str[0].astype(int)
data['Crop'] = label_encoder.transform(data['Crop'])

# Separate features and target
X = data.drop(columns=['Yield'])
y = data['Yield']

# ✅ Handle NaNs in target (drop rows where y is NaN)
if y.isnull().sum() > 0:
    print(f"⚠️ Target has {y.isnull().sum()} missing values. Dropping those rows...")
    data = data.dropna(subset=['Yield'])
    X = data.drop(columns=['Yield'])
    y = data['Yield']

# ✅ Handle NaNs in features (mean imputation)
if X.isnull().sum().sum() > 0:
    print("⚠️ Missing values in features found. Imputing with column means...")
    X = X.fillna(X.mean())

# Scale features
X_scaled = scaler.transform(X)

# Predict
y_pred = model.predict(X_scaled)

# ======================
# 2. Metrics
# ======================
mae = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"✅ Mean Absolute Error: {mae:.2f}")
print(f"✅ R² Score: {r2:.2f}")

# Save metrics to file
with open("model_report.txt", "w") as f:
    f.write("Model Analysis Report\n")
    f.write("======================\n")
    f.write(f"Mean Absolute Error: {mae:.2f}\n")
    f.write(f"R² Score: {r2:.2f}\n")

# Create plots directory if not exists
os.makedirs("plots", exist_ok=True)

# ======================
# 3. Plots
# ======================
sns.set_style("whitegrid")

# Actual vs Predicted
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y, y=y_pred, alpha=0.7)
plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.title("Actual vs Predicted Yield")
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.savefig("plots/actual_vs_predicted.png")
plt.show()

# Residual plot
residuals = y - y_pred
plt.figure(figsize=(8, 6))
sns.histplot(residuals, bins=30, kde=True, color="blue")
plt.title("Residual Distribution")
plt.xlabel("Residuals")
plt.savefig("plots/residual_distribution.png")
plt.show()

# Feature Importance (average from RF & GB)
plt.figure(figsize=(8, 6))
try:
    rf = model.estimators_[0][1]
    gb = model.estimators_[1][1]
    importance_rf = rf.feature_importances_
    importance_gb = gb.feature_importances_
    avg_importance = (importance_rf + importance_gb) / 2
    features = X.columns
    sns.barplot(x=avg_importance, y=features, palette="viridis")
    plt.title("Feature Importance (Average)")
    plt.savefig("plots/feature_importance.png")
    plt.show()
except:
    print("⚠️ Feature importance not available for this model.")

print("\n✅ Analysis complete. Plots saved in 'plots/' folder and report saved as 'model_report.txt'.")
