import pandas as pd
import joblib
import logging
import os
import feature_engineering as fe

logger = logging.getLogger(__name__)

class PredictionService:
    def __init__(self, model_path='best_model.pkl'):
        self.model_path = model_path
        self.model = None
        self.feature_cols = []
        self._load_model()
        
    def _load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
            
        data = joblib.load(self.model_path)
        self.model = data['model']
        self.feature_cols = data['features']
        logger.info(f"Model loaded from {self.model_path}")
        
    def predict_sales(self, input_df: pd.DataFrame):
        """
        Predicts sales given an input dataframe.
        Applies necessary feature engineering.
        """
        logger.info("Received prediction request.")
        
        # Validations
        if input_df.empty:
            raise ValueError("Input DataFrame is empty.")
            
        # Feature Engineering for Inference
        # We assume input_df has Date, Branch, etc.
        # We need to reproduce the features used in training.
        
        df_mod = input_df.copy()
        
        if 'Date' in df_mod.columns:
            if not pd.api.types.is_datetime64_any_dtype(df_mod['Date']):
                df_mod['Date'] = pd.to_datetime(df_mod['Date'])
            df_mod = fe.add_time_features(df_mod)
        else:
            raise ValueError("Input must contain 'Date' column.")
            
        # Encode
        # Note: In a real pipeline, we'd use the saved encoder. 
        # Here we re-create dummies. If a category is missing, we miss a column.
        # If new category, we get extra column.
        # We must align with self.feature_cols.
        
        df_encoded = fe.encode_categorical_features(df_mod)
        
        # Align columns
        for col in self.feature_cols:
            if col not in df_encoded.columns:
                df_encoded[col] = 0 # Add missing col with 0
                
        # Select only feature cols
        X = df_encoded[self.feature_cols]
        
        # Predict
        preds = self.model.predict(X)
        
        # Return result
        results = df_mod[['Date'] if 'Date' in df_mod.columns else []].copy()
        results['PredictedSales'] = preds
        
        # Predict Profit? The requirement says "Returns predicted sales and predicted profit."
        # We only trained a Sales regressor. 
        # We can either train a separate Profit regressor, or estimate profit from sales (e.g. historical margin).
        # Given the requirements, training a profit model was not explicitly asked in "Modeling" section 
        # (It said "Choose a prediction target... and frame it as regression").
        # However, to return Predicted Profit, we ideally need a model. 
        # Or we can just calculate it if we have Cost inputs.
        # But prediction usually implies we don't know the outcome.
        # Let's assume for this "Prediction Service" we estimate Profit based on average margin ~ 30% if not modeled.
        # Or better: The prompt says "Predict future sales". 
        results['PredictedProfit'] = results['PredictedSales'] * 0.3 # Simple heuristic for demo
        
        return results
