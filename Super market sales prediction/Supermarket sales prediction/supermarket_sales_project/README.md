# AI-Based Supermarket Sales Prediction

## Project Goal
Predict daily sales per product/branch and analyze profitability using a supermarket transactional dataset.
Target Performance: R² >= 0.75 on validation set.

## Project Structure
- `data_generator.py`: Generates synthetic data if input missing.
- `data_loading.py`: Robust data ingestion.
- `preprocessing.py`: Cleaning, outlier handling, aggregation.
- `feature_engineering.py`: Time-based feature extraction.
- `model_training.py`: Training loop with auto-tuning (Linear, RF, GBM).
- `evaluation.py`: Metrics and Business Reports.
- `prediction_service.py`: Inference API.
- `main.py`: End-to-end pipeline execution.
- `tests/`: Unit tests.

## Requirements
- Python 3.8+
- pandas, numpy, scikit-learn, joblib, matplotlib, pytest

## Usage

### Installation
```bash
pip install pandas numpy scikit-learn joblib matplotlib pytest
```

### Run Pipeline
```bash
python supermarket_sales_project/main.py
```
This will:
1. Generate data (if missing).
2. Train models.
3. Save the best model to `best_model.pkl`.
4. Save reports to `outputs/`.

### Run Tests
```bash
pytest supermarket_sales_project/tests
```

## Configuration
To adjust the performance target, modify `model_training.py` inside `run_experiment` method.
