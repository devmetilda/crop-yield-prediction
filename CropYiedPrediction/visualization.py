"""
Comprehensive Visualization Module for Crop Yield Prediction
===========================================================
Production-quality visualizations for model evaluation,
data analysis, and performance monitoring.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import learning_curve, validation_curve
import warnings
warnings.filterwarnings('ignore')

from config import config

class ModelVisualizer:
    """Comprehensive model visualization and analysis"""
    
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.logger = config.logger
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def create_evaluation_dashboard(self) -> None:
        """Create comprehensive model evaluation dashboard"""
        self.logger.info("Creating model evaluation dashboard...")
        
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Actual vs Predicted (Test Set)
        ax1 = plt.subplot(3, 3, 1)
        self._plot_actual_vs_predicted(ax1)
        
        # 2. Residuals Analysis
        ax2 = plt.subplot(3, 3, 2)
        self._plot_residuals(ax2)
        
        # 3. Feature Importance
        ax3 = plt.subplot(3, 3, 3)
        self._plot_feature_importance(ax3)
        
        # 4. Cross-Validation Scores
        ax4 = plt.subplot(3, 3, 4)
        self._plot_cv_scores(ax4)
        
        # 5. Learning Curves
        ax5 = plt.subplot(3, 3, 5)
        self._plot_learning_curves(ax5)
        
        # 6. Prediction Error Distribution
        ax6 = plt.subplot(3, 3, 6)
        self._plot_error_distribution(ax6)
        
        # 7. Model Comparison
        ax7 = plt.subplot(3, 3, 7)
        self._plot_model_comparison(ax7)
        
        # 8. Yield Distribution by Crop
        ax8 = plt.subplot(3, 3, 8)
        self._plot_yield_by_crop(ax8)
        
        # 9. Performance by Year
        ax9 = plt.subplot(3, 3, 9)
        self._plot_performance_by_year(ax9)
        
        plt.tight_layout()
        plt.savefig(f"{config.production.plots_dir}/comprehensive_evaluation_dashboard.png", 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        self.logger.info("Evaluation dashboard created successfully")
    
    def _plot_actual_vs_predicted(self, ax) -> None:
        """Plot actual vs predicted values for test set"""
        y_test = self.pipeline.y_test
        y_pred = self.pipeline.test_results['predictions']
        
        ax.scatter(y_test, y_pred, alpha=0.6, s=30)
        
        # Perfect prediction line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        # R² score annotation
        r2 = self.pipeline.test_results['metrics']['r2']
        ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes, 
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel('Actual Yield')
        ax.set_ylabel('Predicted Yield')
        ax.set_title('Actual vs Predicted (Test Set)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_residuals(self, ax) -> None:
        """Plot residuals analysis"""
        y_test = self.pipeline.y_test
        y_pred = self.pipeline.test_results['predictions']
        residuals = y_test - y_pred
        
        ax.scatter(y_pred, residuals, alpha=0.6, s=30)
        ax.axhline(y=0, color='r', linestyle='--', lw=2)
        
        ax.set_xlabel('Predicted Yield')
        ax.set_ylabel('Residuals')
        ax.set_title('Residuals vs Predicted')
        ax.grid(True, alpha=0.3)
    
    def _plot_feature_importance(self, ax) -> None:
        """Plot feature importance"""
        if 'permutation' in self.pipeline.feature_importance:
            importance_data = self.pipeline.feature_importance['permutation']['importances_mean']
            
            # Sort features by importance
            sorted_features = sorted(importance_data.items(), key=lambda x: x[1], reverse=True)
            features, importances = zip(*sorted_features[:10])  # Top 10 features
            
            y_pos = np.arange(len(features))
            ax.barh(y_pos, importances)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(features)
            ax.set_xlabel('Permutation Importance')
            ax.set_title('Top 10 Feature Importance')
            ax.grid(True, alpha=0.3)
    
    def _plot_cv_scores(self, ax) -> None:
        """Plot cross-validation scores comparison"""
        model_names = []
        cv_means = []
        cv_stds = []
        
        for name, results in self.pipeline.cv_results.items():
            model_names.append(name.replace('_', ' ').title())
            cv_means.append(results['cv_mean'])
            cv_stds.append(results['cv_std'])
        
        x_pos = np.arange(len(model_names))
        ax.bar(x_pos, cv_means, yerr=cv_stds, capsize=5, alpha=0.7)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.set_ylabel('R² Score')
        ax.set_title('Cross-Validation Performance')
        ax.grid(True, alpha=0.3)
    
    def _plot_learning_curves(self, ax) -> None:
        """Plot learning curves for the best model"""
        train_sizes, train_scores, val_scores = learning_curve(
            self.pipeline.best_model, self.pipeline.X_train_scaled, self.pipeline.y_train,
            cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='r2', random_state=config.model.random_state
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        
        ax.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        
        ax.set_xlabel('Training Set Size')
        ax.set_ylabel('R² Score')
        ax.set_title('Learning Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_error_distribution(self, ax) -> None:
        """Plot prediction error distribution"""
        y_test = self.pipeline.y_test
        y_pred = self.pipeline.test_results['predictions']
        errors = y_test - y_pred
        
        ax.hist(errors, bins=30, alpha=0.7, density=True, color='skyblue', edgecolor='black')
        
        # Add normal distribution overlay
        mu, sigma = errors.mean(), errors.std()
        x = np.linspace(errors.min(), errors.max(), 100)
        ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', lw=2, label='Normal Distribution')
        
        ax.set_xlabel('Prediction Error')
        ax.set_ylabel('Density')
        ax.set_title('Prediction Error Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_model_comparison(self, ax) -> None:
        """Plot model performance comparison"""
        models = []
        r2_scores = []
        mae_scores = []
        
        for name, results in self.pipeline.cv_results.items():
            models.append(name.replace('_', ' ').title())
            r2_scores.append(results['val_metrics']['r2'])
            mae_scores.append(results['val_metrics']['mae'])
        
        x = np.arange(len(models))
        width = 0.35
        
        ax2 = ax.twinx()
        
        bars1 = ax.bar(x - width/2, r2_scores, width, label='R² Score', alpha=0.7, color='blue')
        bars2 = ax2.bar(x + width/2, mae_scores, width, label='MAE', alpha=0.7, color='red')
        
        ax.set_xlabel('Models')
        ax.set_ylabel('R² Score', color='blue')
        ax2.set_ylabel('MAE', color='red')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    def _plot_yield_by_crop(self, ax) -> None:
        """Plot yield distribution by crop type"""
        try:
            # Reconstruct original data for visualization
            df = pd.read_csv(config.data.final_dataset)
            if 'Crop' in df.columns and 'Yield' in df.columns:
                # Remove missing values first
                df_clean = df.dropna(subset=['Crop', 'Yield'])

                if len(df_clean) > 0:
                    # Get top 10 crops by data availability
                    crop_counts = df_clean['Crop'].value_counts().head(10)
                    top_crops = crop_counts.index.tolist()

                    df_subset = df_clean[df_clean['Crop'].isin(top_crops)]

                    if len(df_subset) > 0:
                        sns.boxplot(data=df_subset, x='Crop', y='Yield', ax=ax)
                        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
                        ax.set_title('Yield Distribution by Crop Type (Top 10)')
                        ax.grid(True, alpha=0.3)
                        return

            # Fallback if data issues
            ax.text(0.5, 0.5, 'Yield by Crop\n(Insufficient clean data)',
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title('Yield Distribution by Crop Type')

        except Exception as e:
            # Fallback for any visualization errors
            ax.text(0.5, 0.5, f'Yield by Crop\n(Visualization error)',
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title('Yield Distribution by Crop Type')
            ax.set_xticks([])
            ax.set_yticks([])
    
    def _plot_performance_by_year(self, ax) -> None:
        """Plot model performance trends by year"""
        # This would require year-wise evaluation
        # For now, show a placeholder
        ax.text(0.5, 0.5, 'Year-wise Performance\n(Requires temporal validation)', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title('Performance by Year')
        ax.set_xticks([])
        ax.set_yticks([])
    
    def create_feature_analysis_plots(self) -> None:
        """Create detailed feature analysis plots"""
        self.logger.info("Creating feature analysis plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Feature Analysis Dashboard', fontsize=16)
        
        # Feature correlation heatmap
        correlation_matrix = pd.DataFrame(self.pipeline.X_train).corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, ax=axes[0,0])
        axes[0,0].set_title('Feature Correlation Matrix')
        
        # Feature importance comparison
        if len(self.pipeline.feature_importance) > 1:
            self._plot_importance_comparison(axes[0,1])
        
        # Feature distributions
        self._plot_feature_distributions(axes[1,0])
        
        # Target variable analysis
        self._plot_target_analysis(axes[1,1])
        
        plt.tight_layout()
        plt.savefig(f"{config.production.plots_dir}/feature_analysis_dashboard.png", 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_importance_comparison(self, ax) -> None:
        """Compare different feature importance methods"""
        importance_data = self.pipeline.feature_importance
        
        if 'builtin' in importance_data and 'permutation' in importance_data:
            builtin_imp = importance_data['builtin']
            perm_imp = importance_data['permutation']['importances_mean']
            
            # Get common features
            common_features = set(builtin_imp.keys()) & set(perm_imp.keys())
            
            builtin_values = [builtin_imp[f] for f in common_features]
            perm_values = [perm_imp[f] for f in common_features]
            
            ax.scatter(builtin_values, perm_values, alpha=0.7)
            ax.plot([0, max(max(builtin_values), max(perm_values))], 
                   [0, max(max(builtin_values), max(perm_values))], 'r--')
            
            ax.set_xlabel('Built-in Importance')
            ax.set_ylabel('Permutation Importance')
            ax.set_title('Feature Importance Methods Comparison')
            ax.grid(True, alpha=0.3)
    
    def _plot_feature_distributions(self, ax) -> None:
        """Plot feature distributions"""
        # Select a few key features for distribution analysis
        key_features = self.pipeline.feature_names[:4]  # First 4 features
        
        for i, feature in enumerate(key_features):
            if feature in self.pipeline.X_train.columns:
                data = self.pipeline.X_train[feature].dropna()
                ax.hist(data, alpha=0.5, label=feature, bins=20)
        
        ax.set_xlabel('Feature Values')
        ax.set_ylabel('Frequency')
        ax.set_title('Feature Distributions')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_target_analysis(self, ax) -> None:
        """Plot target variable analysis"""
        y_train = self.pipeline.y_train
        
        # Histogram with normal distribution overlay
        ax.hist(y_train, bins=30, alpha=0.7, density=True, color='lightblue', edgecolor='black')
        
        # Normal distribution overlay
        mu, sigma = y_train.mean(), y_train.std()
        x = np.linspace(y_train.min(), y_train.max(), 100)
        ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', lw=2, label='Normal Distribution')
        
        ax.set_xlabel('Yield Values')
        ax.set_ylabel('Density')
        ax.set_title('Target Variable Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def create_production_monitoring_plots(self) -> None:
        """Create plots for production monitoring"""
        self.logger.info("Creating production monitoring plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Production Monitoring Dashboard', fontsize=16)
        
        # Model performance metrics
        metrics = self.pipeline.test_results['metrics']
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        
        axes[0,0].bar(metric_names, metric_values, alpha=0.7)
        axes[0,0].set_title('Model Performance Metrics')
        axes[0,0].set_ylabel('Metric Value')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Prediction confidence intervals
        self._plot_prediction_intervals(axes[0,1])
        
        # Error analysis by prediction range
        self._plot_error_by_range(axes[1,0])
        
        # Model stability over CV folds
        self._plot_cv_stability(axes[1,1])
        
        plt.tight_layout()
        plt.savefig(f"{config.production.plots_dir}/production_monitoring_dashboard.png", 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_prediction_intervals(self, ax) -> None:
        """Plot prediction confidence intervals"""
        y_test = self.pipeline.y_test
        y_pred = self.pipeline.test_results['predictions']
        
        # Calculate prediction intervals (simplified)
        residuals = y_test - y_pred
        std_residual = np.std(residuals)
        
        # Sort by predicted values for better visualization
        sorted_indices = np.argsort(y_pred)
        y_test_sorted = y_test.iloc[sorted_indices]
        y_pred_sorted = y_pred[sorted_indices]
        
        x_range = np.arange(len(y_pred_sorted))
        
        ax.plot(x_range, y_test_sorted, 'o', alpha=0.6, label='Actual', markersize=3)
        ax.plot(x_range, y_pred_sorted, '-', alpha=0.8, label='Predicted', linewidth=2)
        
        # Confidence intervals
        upper_bound = y_pred_sorted + 1.96 * std_residual
        lower_bound = y_pred_sorted - 1.96 * std_residual
        
        ax.fill_between(x_range, lower_bound, upper_bound, alpha=0.2, label='95% Confidence Interval')
        
        ax.set_xlabel('Sample Index (sorted by prediction)')
        ax.set_ylabel('Yield')
        ax.set_title('Prediction Confidence Intervals')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_error_by_range(self, ax) -> None:
        """Plot error analysis by prediction range"""
        y_test = self.pipeline.y_test
        y_pred = self.pipeline.test_results['predictions']
        errors = np.abs(y_test - y_pred)
        
        # Create prediction ranges
        pred_ranges = pd.qcut(y_pred, q=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        
        error_by_range = pd.DataFrame({
            'Prediction_Range': pred_ranges,
            'Absolute_Error': errors
        })
        
        sns.boxplot(data=error_by_range, x='Prediction_Range', y='Absolute_Error', ax=ax)
        ax.set_title('Prediction Error by Yield Range')
        ax.set_xlabel('Predicted Yield Range')
        ax.set_ylabel('Absolute Error')
        ax.grid(True, alpha=0.3)
    
    def _plot_cv_stability(self, ax) -> None:
        """Plot cross-validation stability"""
        # Extract CV scores for each model
        model_names = []
        all_scores = []
        
        for name, results in self.pipeline.cv_results.items():
            if 'cv_scores' in results:
                model_names.append(name.replace('_', ' ').title())
                all_scores.append(results['cv_scores'])
        
        if all_scores:
            ax.boxplot(all_scores, labels=model_names)
            ax.set_ylabel('R² Score')
            ax.set_title('Cross-Validation Score Stability')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
    
    def save_individual_plots(self) -> None:
        """Save individual plots for detailed analysis"""
        self.logger.info("Saving individual analysis plots...")
        
        # Individual actual vs predicted plot
        plt.figure(figsize=(10, 8))
        self._plot_actual_vs_predicted(plt.gca())
        plt.savefig(f"{config.production.plots_dir}/actual_vs_predicted_detailed.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Individual feature importance plot
        plt.figure(figsize=(12, 8))
        self._plot_feature_importance(plt.gca())
        plt.savefig(f"{config.production.plots_dir}/feature_importance_detailed.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Individual plots saved successfully")
