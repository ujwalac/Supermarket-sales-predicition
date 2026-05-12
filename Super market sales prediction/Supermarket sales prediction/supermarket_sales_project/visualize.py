import pandas as pd
import matplotlib.pyplot as plt
import logging
import os
import joblib

logger = logging.getLogger(__name__)

def plot_sales_trend(df: pd.DataFrame, output_dir='outputs'):
    """
    Plots daily sales trend.
    Expects df to have 'Date' and 'DailySales'.
    """
    if 'Date' not in df.columns or 'DailySales' not in df.columns:
        logger.warning("Required columns for sales trend missing.")
        return

    logger.info("Plotting Sales Trend...")
    plt.figure(figsize=(12, 6))
    
    # Aggregating just in case input is not fully aggregated by date only
    daily_sales = df.groupby('Date')['DailySales'].sum()
    
    plt.plot(daily_sales.index, daily_sales.values, marker='.', linestyle='-', color='b', alpha=0.7)
    plt.title('Daily Total Sales Over Time')
    plt.xlabel('Date')
    plt.ylabel('Sales ($)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'sales_trend.png')
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved sales trend to {save_path}")

def plot_top_products(df: pd.DataFrame, metric='DailySales', top_n=5, output_dir='outputs'):
    """
    Plots top N products by metric.
    Expects 'Product line' column.
    """
    if 'Product line' not in df.columns or metric not in df.columns:
        logger.warning(f"Columns for top products plot missing: Product line, {metric}")
        return

    logger.info(f"Plotting Top {top_n} Products by {metric}...")
    plt.figure(figsize=(10, 6))
    
    # Group and sum
    top_items = df.groupby('Product line')[metric].sum().sort_values(ascending=True).tail(top_n)
    
    top_items.plot(kind='barh', color='green', alpha=0.7)
    plt.title(f'Top {top_n} Product Lines by {metric}')
    plt.xlabel(metric)
    plt.ylabel('Product Line')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f'top_products_{metric}.png')
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved top products plot to {save_path}")

def plot_feature_importance(model_path, output_dir='outputs'):
    """
    Plots feature importance if the model supports it.
    """
    if not os.path.exists(model_path):
        return

    try:
        data = joblib.load(model_path)
        model = data['model']
        feature_names = data['features']
        
        if hasattr(model, 'feature_importances_'):
            logger.info("Plotting Feature Importance...")
            importances = model.feature_importances_
            indices = importances.argsort()

            plt.figure(figsize=(10, 8))
            plt.title('Feature Importances')
            plt.barh(range(len(indices)), importances[indices], color='purple', align='center')
            plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
            plt.xlabel('Relative Importance')
            plt.tight_layout()
            
            save_path = os.path.join(output_dir, 'feature_importance.png')
            plt.savefig(save_path)
            plt.close()
            logger.info(f"Saved feature importance to {save_path}")
    except Exception as e:
        logger.warning(f"Could not plot feature importance: {e}")

def run_visualizations(df_agg: pd.DataFrame, output_dir='outputs'):
    """
    Runs all visualizations.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    plot_sales_trend(df_agg, output_dir)
    plot_top_products(df_agg, metric='DailySales', output_dir=output_dir)
    
    # If Profit is in Df_agg (it might be sum of 'Profit' if we aggregated it)
    if 'Profit' in df_agg.columns:
         plot_top_products(df_agg, metric='Profit', output_dir=output_dir)
