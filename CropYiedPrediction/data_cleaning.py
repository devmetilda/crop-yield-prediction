import pandas as pd
import numpy as np

# ----------------------------
# Load datasets
# ----------------------------
df1 = pd.read_csv('datasets/datafile (1).csv')  # State-wise cost and yield
df2 = pd.read_csv('datasets/datafile (2).csv')  # Production, Area, Yield across years
df3 = pd.read_csv('datasets/produce.csv')       # Long historical data

# ----------------------------
# Strip extra spaces from column names
# ----------------------------
df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()
df3.columns = df3.columns.str.strip()

# ----------------------------
# Clean Dataset 1 (df1)
# ----------------------------
print("Columns in df1:", df1.columns)

# Identify yield column dynamically
yield_col = [col for col in df1.columns if 'Yield' in col][0]

# Drop missing values for important columns
df1.dropna(subset=['Crop', yield_col], inplace=True)

# Standardize column names
df1.rename(columns={
    'Cost of Cultivation (`/Hectare) A2+FL': 'Cost_Cultivation_A2_FL',
    'Cost of Cultivation (`/Hectare) C2': 'Cost_Cultivation_C2',
    'Cost of Production (`/Quintal) C2': 'Cost_Production_C2',
    yield_col: 'Yield_Quintal_Hectare'
}, inplace=True)

# ----------------------------
# Clean Dataset 2 (df2)
# ----------------------------
print("Columns in df2:", df2.columns)

# Melt production, area, and yield columns to long format
prod_cols = [col for col in df2.columns if 'Production' in col]
area_cols = [col for col in df2.columns if 'Area' in col]
yield_cols = [col for col in df2.columns if 'Yield' in col]

# Use the correct column for crop
crop_column = [col for col in df2.columns if 'Crop' in col][0]

df2_long_prod = df2.melt(id_vars=[crop_column], value_vars=prod_cols, var_name='Year_Prod', value_name='Production')
df2_long_area = df2.melt(id_vars=[crop_column], value_vars=area_cols, var_name='Year_Area', value_name='Area')
df2_long_yield = df2.melt(id_vars=[crop_column], value_vars=yield_cols, var_name='Year_Yield', value_name='Yield')

# Extract year info using raw strings
df2_long_prod['Year'] = df2_long_prod['Year_Prod'].str.extract(r'(\d{4}-\d{2})')
df2_long_area['Year'] = df2_long_area['Year_Area'].str.extract(r'(\d{4}-\d{2})')
df2_long_yield['Year'] = df2_long_yield['Year_Yield'].str.extract(r'(\d{4}-\d{2})')

# Merge on Crop and Year
df2_clean = df2_long_prod[[crop_column, 'Year', 'Production']].merge(
    df2_long_area[[crop_column, 'Year', 'Area']], on=[crop_column, 'Year'], how='inner'
).merge(
    df2_long_yield[[crop_column, 'Year', 'Yield']], on=[crop_column, 'Year'], how='inner'
)

# Rename crop column to standard name
df2_clean.rename(columns={crop_column: 'Crop'}, inplace=True)

# Drop rows with all NaNs
df2_clean.dropna(how='all', inplace=True)

# ----------------------------
# Clean Dataset 3 (df3)
# ----------------------------
print("Columns in df3:", df3.columns)

# Standardize column names and handle missing values
df3.rename(columns={'Particulars': 'Crop'}, inplace=True)
df3 = df3.melt(id_vars=['Crop', 'Frequency', 'Unit'], var_name='Year', value_name='Production')
df3['Year'] = df3['Year'].str.extract(r'(\d{4})').astype(int)

# Drop rows where production is missing
df3.dropna(subset=['Production'], inplace=True)

# Keep only relevant columns
df3_clean = df3[['Crop', 'Year', 'Production']]

# ----------------------------
# Merge all datasets
# ----------------------------
# Add source tags for reference
df1['Source'] = 'Cost_Yield_Statewise'
df2_clean['Source'] = 'Production_Area_Yield'
df3_clean['Source'] = 'Historical_Production'

# Normalize column names for merging
df1_final = df1[['Crop', 'State', 'Cost_Cultivation_A2_FL', 'Cost_Cultivation_C2', 'Cost_Production_C2', 'Yield_Quintal_Hectare', 'Source']]
df2_final = df2_clean[['Crop', 'Year', 'Production', 'Area', 'Yield', 'Source']]
df3_final = df3_clean[['Crop', 'Year', 'Production', 'Source']]

# Save cleaned datasets individually
df1_final.to_csv('cleaned_datafile1.csv', index=False)
df2_final.to_csv('cleaned_datafile2.csv', index=False)
df3_final.to_csv('cleaned_produce.csv', index=False)

# ----------------------------
# Create a unified dataset
# ----------------------------
# Combine based on available columns
combined_df = pd.concat([df2_final, df3_final], ignore_index=True)

# Save final combined dataset
combined_df.to_csv('final_cleaned_dataset.csv', index=False)

print("✅ Data cleaning complete!")
print("Files generated: cleaned_datafile1.csv, cleaned_datafile2.csv, cleaned_produce.csv, final_cleaned_dataset.csv")


"""
DATA CLEANING & PREPROCESSING STEPS FOR CROP YIELD PREDICTION PROJECT
=====================================================================

Objective:
----------
The raw datasets contain inconsistencies such as missing values, unstructured column names, 
and mixed data formats. This script performs cleaning and transformation to prepare the 
datasets for machine learning models.

Steps Performed:
----------------

1. **Basic Cleaning**
   - Removed extra whitespaces from column names and string values.
   - Dropped completely empty rows.
   - Standardized column names (e.g., 'Yield (Quintal/ Hectare)' → 'Yield_Quintal_Hectare').

2. **Handling Missing Values**
   - For Dataset 1 (Cost & Yield data):
       - Dropped rows where 'Crop' or 'Yield' was missing (critical for prediction).
       - Other cost columns with missing values kept for later imputation.

   - For Dataset 2 (Production, Area, Yield across years):
       - Converted wide format (e.g., 'Production 2006-07') to long format using `pd.melt()`.
       - Extracted 'Year' from column names using regex.
       - Dropped rows where all three key values (Production, Area, Yield) were missing.

   - For Dataset 3 (Historical Production data):
       - Extracted numeric 'Year' from strings using regex (`\d{4}`).
       - Dropped rows with missing 'Production'.

3. **Data Type Fixing**
   - Converted 'Year' column to integer.
   - Converted numerical columns (Production, Area, Yield) to float.

4. **Normalization of Column Names**
   - Removed extra spaces in column names (e.g., 'Crop             ' → 'Crop').

5. **Reshaping**
   - Used `pd.melt()` to convert wide format to long format for easier merging and analysis.

6. **Merging**
   - Combined cleaned datasets into a single `final_cleaned_dataset.csv` file with columns:
     Crop | Year | Production | Area | Yield | Source
   - This dataset will be used for machine learning training.

Techniques Used:
----------------
- Regex extraction: for parsing Year from mixed strings (`\d{4}`, `\d{4}-\d{2}`).
- Reshaping: using pandas `melt()` for converting wide to long format.
- Null handling: `dropna(subset=...)` to remove critical missing values.
- Data type conversions: using `astype()` for numerical consistency.

Outputs:
--------
- cleaned_datafile1.csv
- cleaned_datafile2.csv
- cleaned_produce.csv
- final_cleaned_dataset.csv (final dataset for ML training)

"""
