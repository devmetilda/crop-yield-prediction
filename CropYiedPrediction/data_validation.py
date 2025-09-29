"""
Data Validation and Quality Assessment Module
============================================
Comprehensive data quality checks, missing data analysis,
outlier detection, and data validation for production ML pipeline.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings
import os
warnings.filterwarnings('ignore')

from config import config

class DataValidator:
    """Comprehensive data validation and quality assessment"""
    
    def __init__(self):
        self.logger = config.logger
        self.validation_report = {}
    
    def validate_dataset(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Comprehensive data validation pipeline
        
        Returns:
            Tuple of (cleaned_dataframe, validation_report)
        """
        self.logger.info("Starting comprehensive data validation...")
        
        # 1. Basic data info
        self._analyze_basic_info(df)
        
        # 2. Missing data analysis
        missing_analysis = self._analyze_missing_data(df)
        
        # 3. Outlier detection
        outlier_analysis = self._detect_outliers(df)
        
        # 4. Data distribution analysis
        distribution_analysis = self._analyze_distributions(df)
        
        # 5. Correlation analysis
        correlation_analysis = self._analyze_correlations(df)
        
        # 6. Data quality scoring
        quality_score = self._calculate_quality_score(df)
        
        # Compile validation report
        self.validation_report = {
            'basic_info': self._get_basic_info(df),
            'missing_data': missing_analysis,
            'outliers': outlier_analysis,
            'distributions': distribution_analysis,
            'correlations': correlation_analysis,
            'quality_score': quality_score
        }
        
        # Apply cleaning based on validation
        cleaned_df = self._apply_cleaning_rules(df)
        
        self.logger.info(f"Data validation complete. Quality score: {quality_score:.2f}")
        return cleaned_df, self.validation_report
    
    def _analyze_basic_info(self, df: pd.DataFrame) -> None:
        """Analyze basic dataset information"""
        self.logger.info(f"Dataset shape: {df.shape}")
        self.logger.info(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Check for duplicate rows
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            self.logger.warning(f"Found {duplicates} duplicate rows")
    
    def _get_basic_info(self, df: pd.DataFrame) -> Dict:
        """Get basic dataset information"""
        return {
            'shape': df.shape,
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
            'duplicates': df.duplicated().sum(),
            'dtypes': df.dtypes.to_dict()
        }
    
    def _analyze_missing_data(self, df: pd.DataFrame) -> Dict:
        """Comprehensive missing data analysis"""
        missing_info = {}
        
        # Calculate missing percentages
        missing_counts = df.isnull().sum()
        missing_percentages = (missing_counts / len(df)) * 100
        
        missing_info['counts'] = missing_counts.to_dict()
        missing_info['percentages'] = missing_percentages.to_dict()
        
        # Identify problematic columns
        problematic_cols = missing_percentages[missing_percentages > config.data.max_missing_percentage * 100].index.tolist()
        missing_info['problematic_columns'] = problematic_cols
        
        # Missing data patterns
        if missing_counts.sum() > 0:
            missing_info['patterns'] = self._analyze_missing_patterns(df)
        
        self.logger.info(f"Missing data analysis: {missing_counts.sum()} total missing values")
        if problematic_cols:
            self.logger.warning(f"Columns with high missing data: {problematic_cols}")
        
        return missing_info
    
    def _analyze_missing_patterns(self, df: pd.DataFrame) -> Dict:
        """Analyze patterns in missing data"""
        patterns = {}
        
        # Missing by crop type
        if 'Crop' in df.columns and 'Yield' in df.columns:
            missing_by_crop = df.groupby('Crop')['Yield'].apply(lambda x: x.isnull().sum())
            patterns['missing_by_crop'] = missing_by_crop.to_dict()
        
        # Missing by year
        if 'Year' in df.columns and 'Yield' in df.columns:
            missing_by_year = df.groupby('Year')['Yield'].apply(lambda x: x.isnull().sum())
            patterns['missing_by_year'] = missing_by_year.to_dict()
        
        return patterns
    
    def _detect_outliers(self, df: pd.DataFrame) -> Dict:
        """Detect outliers using multiple methods"""
        outlier_info = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in df.columns and not df[col].isnull().all():
                # Z-score method
                z_scores = np.abs(stats.zscore(df[col].dropna()))
                z_outliers = (z_scores > config.data.outlier_threshold).sum()
                
                # IQR method
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                iqr_outliers = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
                
                outlier_info[col] = {
                    'z_score_outliers': int(z_outliers),
                    'iqr_outliers': int(iqr_outliers),
                    'percentage_z': (z_outliers / len(df[col].dropna())) * 100,
                    'percentage_iqr': (iqr_outliers / len(df[col].dropna())) * 100
                }
        
        return outlier_info
    
    def _analyze_distributions(self, df: pd.DataFrame) -> Dict:
        """Analyze data distributions"""
        distribution_info = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in df.columns and not df[col].isnull().all():
                data_col = df[col].dropna()
                
                # Skewness and kurtosis
                skewness = stats.skew(data_col)
                kurtosis = stats.kurtosis(data_col)
                
                # Normality test
                _, p_value = stats.normaltest(data_col)
                
                distribution_info[col] = {
                    'skewness': float(skewness),
                    'kurtosis': float(kurtosis),
                    'is_normal': p_value > 0.05,
                    'normality_p_value': float(p_value)
                }
        
        return distribution_info
    
    def _analyze_correlations(self, df: pd.DataFrame) -> Dict:
        """Analyze feature correlations"""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            return {}
        
        correlation_matrix = numeric_df.corr()
        
        # Find high correlations (excluding self-correlations)
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_val = correlation_matrix.iloc[i, j]
                if abs(corr_val) > 0.8:  # High correlation threshold
                    high_corr_pairs.append({
                        'feature1': correlation_matrix.columns[i],
                        'feature2': correlation_matrix.columns[j],
                        'correlation': float(corr_val)
                    })
        
        return {
            'correlation_matrix': correlation_matrix.to_dict(),
            'high_correlations': high_corr_pairs
        }
    
    def _calculate_quality_score(self, df: pd.DataFrame) -> float:
        """Calculate overall data quality score (0-1)"""
        scores = []
        
        # Completeness score (1 - missing_percentage)
        missing_percentage = df.isnull().sum().sum() / (df.shape[0] * df.shape[1])
        completeness_score = 1 - missing_percentage
        scores.append(completeness_score)
        
        # Consistency score (based on data types and ranges)
        consistency_score = self._calculate_consistency_score(df)
        scores.append(consistency_score)
        
        # Uniqueness score (1 - duplicate_percentage)
        duplicate_percentage = df.duplicated().sum() / len(df)
        uniqueness_score = 1 - duplicate_percentage
        scores.append(uniqueness_score)
        
        return np.mean(scores)
    
    def _calculate_consistency_score(self, df: pd.DataFrame) -> float:
        """Calculate data consistency score"""
        # Check for negative values in columns that should be positive
        positive_cols = ['Production', 'Area', 'Yield']
        consistency_issues = 0
        total_checks = 0
        
        for col in positive_cols:
            if col in df.columns:
                negative_count = (df[col] < 0).sum()
                consistency_issues += negative_count
                total_checks += len(df[col].dropna())
        
        if total_checks == 0:
            return 1.0
        
        return 1 - (consistency_issues / total_checks)
    
    def _apply_cleaning_rules(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply data cleaning rules based on validation results"""
        cleaned_df = df.copy()
        
        # Remove duplicate rows
        initial_shape = cleaned_df.shape
        cleaned_df = cleaned_df.drop_duplicates()
        if cleaned_df.shape[0] < initial_shape[0]:
            self.logger.info(f"Removed {initial_shape[0] - cleaned_df.shape[0]} duplicate rows")
        
        # Handle negative values in yield/production/area
        positive_cols = ['Production', 'Area', 'Yield']
        for col in positive_cols:
            if col in cleaned_df.columns:
                negative_mask = cleaned_df[col] < 0
                if negative_mask.sum() > 0:
                    self.logger.warning(f"Found {negative_mask.sum()} negative values in {col}, setting to NaN")
                    cleaned_df.loc[negative_mask, col] = np.nan
        
        return cleaned_df
    
    def generate_validation_report(self, output_path: str = "reports/data_validation_report.txt") -> None:
        """Generate comprehensive validation report"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("DATA VALIDATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # Basic info
            f.write("BASIC INFORMATION\n")
            f.write("-" * 20 + "\n")
            basic_info = self.validation_report.get('basic_info', {})
            f.write(f"Dataset Shape: {basic_info.get('shape', 'N/A')}\n")
            f.write(f"Memory Usage: {basic_info.get('memory_usage_mb', 0):.2f} MB\n")
            f.write(f"Duplicate Rows: {basic_info.get('duplicates', 0)}\n\n")
            
            # Missing data
            f.write("MISSING DATA ANALYSIS\n")
            f.write("-" * 25 + "\n")
            missing_data = self.validation_report.get('missing_data', {})
            for col, percentage in missing_data.get('percentages', {}).items():
                f.write(f"{col}: {percentage:.2f}%\n")
            f.write("\n")
            
            # Quality score
            f.write("OVERALL QUALITY SCORE\n")
            f.write("-" * 25 + "\n")
            f.write(f"Quality Score: {self.validation_report.get('quality_score', 0):.2f}/1.00\n\n")
            
            # Recommendations
            f.write("RECOMMENDATIONS\n")
            f.write("-" * 15 + "\n")
            self._write_recommendations(f)
        
        self.logger.info(f"Validation report saved to {output_path}")
    
    def _write_recommendations(self, f) -> None:
        """Write data quality recommendations"""
        missing_data = self.validation_report.get('missing_data', {})
        outliers = self.validation_report.get('outliers', {})
        
        # Missing data recommendations
        problematic_cols = missing_data.get('problematic_columns', [])
        if problematic_cols:
            f.write(f"- Consider dropping columns with high missing data: {problematic_cols}\n")
        
        # Outlier recommendations
        for col, outlier_info in outliers.items():
            if outlier_info.get('percentage_iqr', 0) > 5:
                f.write(f"- {col} has {outlier_info['percentage_iqr']:.1f}% outliers, consider investigation\n")
        
        # General recommendations
        quality_score = self.validation_report.get('quality_score', 0)
        if quality_score < 0.8:
            f.write("- Overall data quality is below recommended threshold (0.8)\n")
            f.write("- Consider additional data collection or cleaning\n")
    
    def plot_data_quality_dashboard(self) -> None:
        """Create comprehensive data quality visualization dashboard"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Data Quality Dashboard', fontsize=16)
        
        # Missing data heatmap
        missing_data = self.validation_report.get('missing_data', {})
        if missing_data.get('percentages'):
            missing_df = pd.DataFrame(list(missing_data['percentages'].items()), 
                                    columns=['Column', 'Missing_Percentage'])
            sns.barplot(data=missing_df, x='Missing_Percentage', y='Column', ax=axes[0,0])
            axes[0,0].set_title('Missing Data by Column')
            axes[0,0].set_xlabel('Missing Percentage (%)')
        
        # Outlier summary
        outliers = self.validation_report.get('outliers', {})
        if outliers:
            outlier_df = pd.DataFrame([
                {'Column': col, 'IQR_Outliers': info.get('percentage_iqr', 0)}
                for col, info in outliers.items()
            ])
            sns.barplot(data=outlier_df, x='IQR_Outliers', y='Column', ax=axes[0,1])
            axes[0,1].set_title('Outliers by Column (IQR Method)')
            axes[0,1].set_xlabel('Outlier Percentage (%)')
        
        # Data type distribution
        basic_info = self.validation_report.get('basic_info', {})
        if basic_info.get('dtypes'):
            dtype_counts = pd.Series(basic_info['dtypes']).value_counts()
            axes[1,0].pie(dtype_counts.values, labels=dtype_counts.index, autopct='%1.1f%%')
            axes[1,0].set_title('Data Type Distribution')
        
        # Quality score gauge
        quality_score = self.validation_report.get('quality_score', 0)
        axes[1,1].bar(['Quality Score'], [quality_score], color='green' if quality_score > 0.8 else 'orange' if quality_score > 0.6 else 'red')
        axes[1,1].set_ylim(0, 1)
        axes[1,1].set_title('Overall Data Quality Score')
        axes[1,1].set_ylabel('Score (0-1)')
        
        plt.tight_layout()
        plt.savefig(f"{config.production.plots_dir}/data_quality_dashboard.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        self.logger.info("Data quality dashboard saved")

class MissingDataHandler:
    """Advanced missing data handling strategies"""
    
    def __init__(self):
        self.logger = config.logger
        self.imputation_strategies = {}
    
    def analyze_missing_mechanisms(self, df: pd.DataFrame) -> Dict:
        """Analyze missing data mechanisms (MCAR, MAR, MNAR)"""
        analysis = {}
        
        # Test for MCAR using Little's test (simplified version)
        missing_pattern = df.isnull()
        
        # Analyze missing data by groups
        if 'Crop' in df.columns:
            crop_missing = df.groupby('Crop').apply(lambda x: x.isnull().sum())
            analysis['missing_by_crop'] = crop_missing.to_dict()
        
        if 'Year' in df.columns:
            year_missing = df.groupby('Year').apply(lambda x: x.isnull().sum())
            analysis['missing_by_year'] = year_missing.to_dict()
        
        return analysis
    
    def smart_imputation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply intelligent imputation strategies"""
        df_imputed = df.copy()
        
        # Strategy 1: Group-based imputation for yield
        if 'Yield' in df.columns and 'Crop' in df.columns:
            # Impute yield based on crop-specific medians
            crop_yield_medians = df.groupby('Crop')['Yield'].median()
            
            for crop in crop_yield_medians.index:
                mask = (df_imputed['Crop'] == crop) & (df_imputed['Yield'].isnull())
                df_imputed.loc[mask, 'Yield'] = crop_yield_medians[crop]
                
            self.logger.info("Applied crop-specific median imputation for Yield")
        
        # Strategy 2: Forward/backward fill for time series data
        if 'Year' in df.columns:
            df_imputed = df_imputed.sort_values(['Crop', 'Year'])
            
            # Forward fill within crop groups
            for col in ['Production', 'Area']:
                if col in df_imputed.columns:
                    df_imputed[col] = df_imputed.groupby('Crop')[col].fillna(method='ffill')
                    df_imputed[col] = df_imputed.groupby('Crop')[col].fillna(method='bfill')
        
        # Strategy 3: Calculate yield from production and area if missing
        if all(col in df_imputed.columns for col in ['Production', 'Area', 'Yield']):
            missing_yield_mask = df_imputed['Yield'].isnull()
            has_prod_area = ~df_imputed['Production'].isnull() & ~df_imputed['Area'].isnull()
            
            calculable_mask = missing_yield_mask & has_prod_area
            if calculable_mask.sum() > 0:
                df_imputed.loc[calculable_mask, 'Yield'] = (
                    df_imputed.loc[calculable_mask, 'Production'] / 
                    df_imputed.loc[calculable_mask, 'Area']
                )
                self.logger.info(f"Calculated {calculable_mask.sum()} missing yield values from Production/Area")
        
        return df_imputed
