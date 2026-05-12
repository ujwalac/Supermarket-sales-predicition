import pandas as pd
import numpy as np
import logging
import os
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

def calculate_metrics(y_true, y_pred):
    """
    Calculates R2, RMSE, MAE.
    """
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return {'R2': r2, 'RMSE': rmse, 'MAE': mae}

def save_evaluation_results(metrics, output_dir='outputs'):
    """
    Saves metrics to CSV.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    df_metrics = pd.DataFrame([metrics])
    file_path = os.path.join(output_dir, 'metrics.csv')
    df_metrics.to_csv(file_path, index=False)
    logger.info(f"Saved metrics to {file_path}")

def generate_business_report(df: pd.DataFrame, output_dir='outputs'):
    """
    Generates Top N Products by Sales and Profit.
    Expects DataFrame with 'Product line', 'Total', 'Profit' columns.
    If aggregated to 'Product line', use that level. 
    If raw data, use 'Product line'.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    logger.info("Generating business report...")
    
    # Check granularity. If 'Product line' exists, group by it.
    if 'Product line' in df.columns:
        # Top 5 by Sales
        top_sales = df.groupby('Product line')['Total'].sum().sort_values(ascending=False).head(5)
        top_sales.to_csv(os.path.join(output_dir, 'top_products_sales.csv'))
        logger.info("Saved Top Products by Sales.")
        
        # Top 5 by Profit
        if 'Profit' in df.columns:
            top_profit = df.groupby('Product line')['Profit'].sum().sort_values(ascending=False).head(5)
            top_profit.to_csv(os.path.join(output_dir, 'top_products_profit.csv'))
            logger.info("Saved Top Products by Profit.")
            
        # Top 5 Frequent (Quantity)
        if 'Quantity' in df.columns:
            top_qty = df.groupby('Product line')['Quantity'].sum().sort_values(ascending=False).head(5)
            top_qty.to_csv(os.path.join(output_dir, 'top_products_quantity.csv'))
            logger.info("Saved Top Products by Quantity.")
    else:
        logger.warning("'Product line' column not found. Skipping product report.")

def plot_residuals(y_true, y_pred, output_dir='outputs'):
    """
    Saves a residual plot.
    """
    residuals = y_true - y_pred
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel('Predicted')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.savefig(os.path.join(output_dir, 'residuals.png'))
    plt.close()
    logger.info("Saved residual plot.")
