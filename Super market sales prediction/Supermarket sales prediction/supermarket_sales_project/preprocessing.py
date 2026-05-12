import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handles missing values in the dataframe.
    - numeric: impute with median
    - categorical: impute with mode or 'Unknown'
    """
    logger.info("Handling missing values...")
    df_clean = df.copy()
    
    # Check for nulls
    if df_clean.isnull().sum().sum() == 0:
        logger.info("No missing values found.")
        return df_clean

    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    categorical_cols = df_clean.select_dtypes(exclude=[np.number]).columns
    
    for col in numeric_cols:
        if df_clean[col].isnull().any():
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            logger.info(f"Imputed missing values in {col} with median: {median_val}")
            
    for col in categorical_cols:
        if df_clean[col].isnull().any():
            mode_val = df_clean[col].mode()[0]
            df_clean[col].fillna(mode_val, inplace=True)
            logger.info(f"Imputed missing values in {col} with mode: {mode_val}")
            
    return df_clean

def convert_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts columns to appropriate data types.
    ESPECIALLY Date column to datetime.
    """
    logger.info("Converting data types...")
    df_mod = df.copy()
    
    if 'Date' in df_mod.columns:
        df_mod['Date'] = pd.to_datetime(df_mod['Date'])
        logger.info("Converted 'Date' to datetime.")
    else:
        logger.warning("'Date' column not found. Time-based features will be skipped.")
        
    return df_mod

def handle_outliers(df: pd.DataFrame, cols=['UnitPrice', 'Quantity']) -> pd.DataFrame:
    """
    Caps outliers using IQR method for specified columns.
    """
    logger.info(f"Handling outliers for {cols}...")
    df_mod = df.copy()
    
    for col in cols:
        if col in df_mod.columns:
            Q1 = df_mod[col].quantile(0.25)
            Q3 = df_mod[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers_count = ((df_mod[col] < lower_bound) | (df_mod[col] > upper_bound)).sum()
            
            # Cap values
            df_mod[col] = np.where(df_mod[col] < lower_bound, lower_bound, df_mod[col])
            df_mod[col] = np.where(df_mod[col] > upper_bound, upper_bound, df_mod[col])
            
            if outliers_count > 0:
                logger.info(f"Capped {outliers_count} outliers in {col}. Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
        else:
            logger.warning(f"Column {col} not found for outlier handling.")
            
    return df_mod

def aggregate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates the data to [Date, Branch, Product line] grain.
    Target Variable: TotalSales (sum of Total)
    
    Returns a dataframe ready for feature engineering on daily sales.
    """
    logger.info("Aggregating data to Daily Sales per Branch per Product Line...")
    
    # Ensure Date is datetime
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        df['Date'] = pd.to_datetime(df['Date'])
        
    # Group by
    groupby_cols = ['Date', 'Branch', 'Product line']
    
    # We aggregate Total (Sales), Quantity, and assume UnitPrice is mean (or we can drop it)
    # also we need to keep Cost/Profit if available.
    
    agg_dict = {
        'Total': 'sum',
        'Quantity': 'sum',
        'UnitPrice': 'mean', # Average price for that day/product
    }
    
    if 'UnitCost' in df.columns:
        agg_dict['UnitCost'] = 'mean'
    
    # If we have calculated Profit column, sum it
    if 'Profit' in df.columns:
        agg_dict['Profit'] = 'sum'
        
    df_agg = df.groupby(groupby_cols).agg(agg_dict).reset_index()
    
    # Rename Total to DailySales
    df_agg.rename(columns={'Total': 'DailySales'}, inplace=True)
    
    logger.info(f"Aggregated data shape: {df_agg.shape}")
    return df_agg

def preprocess_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Runs the full preprocessing pipeline on raw data.
    """
    df = handle_missing_values(df)
    df = convert_dtypes(df)
    df = handle_outliers(df)
    # Aggregation happens LATER or NOW? 
    # The requirement says "Aggregate to a suitable prediction grain". 
    # If we do it here, then feature engineering runs on aggregated data.
    # Feature engineering (day of week etc) works on aggregated data too since we have Date.
    # So yes, run aggregation here.
    return df
