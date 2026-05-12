import pandas as pd
import logging
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import data_loading as dl
import preprocessing as pp
import feature_engineering as fe
import model_training as mt
import evaluation as eval_module
import prediction_service as ps
import visualize as viz

# Setup logging
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler("pipeline.log"),
                        logging.StreamHandler(sys.stdout)
                    ])
logger = logging.getLogger(__name__)

def main():
    logger.info("Starting AI-Based Supermarket Sales Prediction Pipeline...")
    
    # 1. Load Data
    data_file = "supermarket_sales.csv"
    if not os.path.exists(data_file):
        # Generate if missing
        import data_generator
        data_generator.generate_synthetic_data(data_file)
        
    try:
        df_raw = dl.load_data(data_file)
        dl.validate_schema(df_raw, required_columns=['Date', 'Branch', 'Product line', 'Quantity', 'UnitPrice'])
    except Exception as e:
        logger.error(f"Data loading failed: {e}")
        return

    # 2. Preprocess & Business Features (Raw Grain)
    # Handle missing, standard cleaning
    df_clean = pp.handle_missing_values(df_raw)
    df_clean = pp.convert_dtypes(df_clean)
    df_clean = pp.handle_outliers(df_clean)
    
    # Add Profit/Total features BEFORE aggregation to preserve transaction logic
    df_enriched = fe.add_business_features(df_clean)
    
    # Generate Reports on Enriched Raw Data
    eval_module.generate_business_report(df_enriched)
    
    # 3. Aggregation (Prediction Grain)
    # Target: Daily Sales per Branch per Product Line
    df_agg = pp.aggregate_data(df_enriched)
    
    # 4. Feature Engineering (ML Features)
    df_features = fe.add_time_features(df_agg)
    df_final = fe.encode_categorical_features(df_features)
    
    # 5. Model Training
    trainer = mt.ModelTrainer(target='DailySales')
    model, score = trainer.run_experiment(df_final)
    
    trainer.save_model()
    
    # 6. Final Evaluation
    logger.info("--- Final Evaluation ---")
    logger.info(f"Final Model: {trainer.best_model_name}")
    logger.info(f"Validation R2: {score:.4f}")
    
    # Save Metrics
    metrics = {'Model': trainer.best_model_name, 'R2': score}
    eval_module.save_evaluation_results(metrics)
    
    # Verify Prediction Service
    logger.info("--- Verifying Prediction Service ---")
    try:
        service = ps.PredictionService()
        sample_input = df_agg.sample(5).copy()
        
        preds = service.predict_sales(sample_input)
        print("Sample Predictions:")
        print(preds)
    except Exception as e:
        logger.error(f"Prediction service failed: {e}")

    # 7. Visualization
    logger.info("--- Generating Visualizations ---")
    viz.run_visualizations(df_agg)
    viz.plot_feature_importance('best_model.pkl')

    logger.info("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
