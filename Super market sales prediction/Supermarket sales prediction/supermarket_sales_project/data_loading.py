import pandas as pd
import os
import logging
from typing import Optional

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data(file_path: str, encoding: str = 'utf-8') -> pd.DataFrame:
    """
    Loads supermarket sales data from a CSV file.
    
    Args:
        file_path (str): Path to the CSV file.
        encoding (str): File encoding. Defaults to 'utf-8'.
        
    Returns:
        pd.DataFrame: Loaded dataframe.
        
    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty or cannot be parsed.
    """
    logger.info(f"Attempting to load data from {file_path}")
    
    if not os.path.exists(file_path):
        error_msg = f"File not found at: {file_path}. Please check the path and try again."
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)
        
    try:
        # Check if file is empty
        if os.path.getsize(file_path) == 0:
            error_msg = f"The file at {file_path} is empty."
            logger.error(error_msg)
            raise ValueError(error_msg)

        df = pd.read_csv(file_path, encoding=encoding)
        
        if df.empty:
            error_msg = "The loaded CSV file contains no data."
            logger.error(error_msg)
            raise ValueError(error_msg)
            
        logger.info(f"Successfully loaded data. Shape: {df.shape}")
        return df
        
    except pd.errors.EmptyDataError:
        error_msg = f"File {file_path} is empty or unreadable."
        logger.error(error_msg)
        raise ValueError(error_msg)
    except UnicodeDecodeError:
        logger.warning(f"Failed to load with {encoding}, trying 'latin1'...")
        try:
            df = pd.read_csv(file_path, encoding='latin1')
            logger.info(f"Successfully loaded data with 'latin1'. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Failed to load data handling encoding issues: {e}")
            raise
    except Exception as e:
        logger.error(f"Unexpected error loading data: {e}")
        raise

def validate_schema(df: pd.DataFrame, required_columns: list) -> bool:
    """
    Validates that the dataframe contains the required columns.
    
    Args:
        df (pd.DataFrame): Dataframe to validate.
        required_columns (list): List of required column names.
        
    Returns:
        bool: True if valid.
        
    Raises:
        ValueError: If columns are missing.
    """
    missing_cols = [col for col in required_columns if col not in df.columns]
    
    if missing_cols:
        error_msg = f"Missing required columns: {missing_cols}. Please check the input file schema."
        logger.error(error_msg)
        raise ValueError(error_msg)
        
    logger.info("Schema validation passed.")
    return True
