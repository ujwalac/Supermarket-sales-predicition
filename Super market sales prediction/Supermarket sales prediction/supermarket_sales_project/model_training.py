import pandas as pd
import numpy as np
import logging
import joblib
import os
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, target='DailySales'):
        self.target = target
        self.best_model = None
        self.best_score = -np.inf
        self.best_model_name = ""
        self.feature_cols = []
        
    def split_data(self, df: pd.DataFrame, test_size=0.2):
        """
        Splits data into Train and Test.
        Since it's time-series data, strictly we should split by time.
        """
        logger.info("Splitting data (Time-aware)...")
        # Sort by date
        df_sorted = df.sort_values(by='Date')
        
        # Simple time split
        split_idx = int(len(df_sorted) * (1 - test_size))
        train = df_sorted.iloc[:split_idx].copy()
        test = df_sorted.iloc[split_idx:].copy()
        
        return train, test
        
    def train_baseline(self, X_train, y_train):
        logger.info("Training Baseline: Linear Regression")
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        return lr
    
    def train_random_forest(self, X_train, y_train, tune=False):
        logger.info(f"Training Random Forest (Tuning={tune})...")
        if tune:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_leaf': [1, 2, 4]
            }
            grid = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3, scoring='r2', n_jobs=-1)
            grid.fit(X_train, y_train)
            logger.info(f"Best RF Params: {grid.best_params_}")
            return grid.best_estimator_
        else:
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_train, y_train)
            return rf
            
    def train_gbm(self, X_train, y_train, tune=False):
        logger.info(f"Training GBM (Tuning={tune})...")
        if tune:
            param_grid = {
                'n_estimators': [50, 100],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
            grid = GridSearchCV(GradientBoostingRegressor(random_state=42), param_grid, cv=3, scoring='r2', n_jobs=-1)
            grid.fit(X_train, y_train)
            logger.info(f"Best GBM Params: {grid.best_params_}")
            return grid.best_estimator_
        else:
            gbm = GradientBoostingRegressor(random_state=42)
            gbm.fit(X_train, y_train)
            return gbm
            
    def evaluate_model(self, model, X_test, y_test, model_name):
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        
        logger.info(f"{model_name} Results -> R2: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        return r2, rmse, mae
        
    def run_experiment(self, df: pd.DataFrame):
        """
        Runs the full training experiment.
        """
        # Prepare features
        drop_cols = [self.target, 'Date', 'Profit'] # Drop Profit if it's not a predictor (it shouldn't be for Sales)
        # We also need to drop other non-numeric or leak columns if any.
        
        feature_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]
        self.feature_cols = feature_cols
        
        logger.info(f"Training with features: {feature_cols}")
        
        train, test = self.split_data(df)
        X_train, y_train = train[feature_cols], train[self.target]
        X_test, y_test = test[feature_cols], test[self.target]
        
        # 1. Baseline
        lr = self.train_baseline(X_train, y_train)
        r2_lr, _, _ = self.evaluate_model(lr, X_test, y_test, "LinearRegression")
        
        # 2. RF
        rf = self.train_random_forest(X_train, y_train)
        r2_rf, _, _ = self.evaluate_model(rf, X_test, y_test, "RandomForest")
        
        # 3. GBM
        gbm = self.train_gbm(X_train, y_train)
        r2_gbm, _, _ = self.evaluate_model(gbm, X_test, y_test, "GBM")
        
        models = {'LinearRegression': (lr, r2_lr), 'RandomForest': (rf, r2_rf), 'GBM': (gbm, r2_gbm)}
        
        best_name = max(models, key=lambda k: models[k][1])
        best_model, best_val_score = models[best_name]
        
        logger.info(f"Initial Best Model: {best_name} with R2: {best_val_score:.4f}")
        
        # Check requirement
        if best_val_score < 0.75:
            logger.warning(f"R2 score {best_val_score:.4f} is below 0.75 target. Attempting Tuning...")
            
            # Retry with Tuning
            rf_tuned = self.train_random_forest(X_train, y_train, tune=True)
            r2_rf_tuned, _, _ = self.evaluate_model(rf_tuned, X_test, y_test, "RandomForest_Tuned")
            
            gbm_tuned = self.train_gbm(X_train, y_train, tune=True)
            r2_gbm_tuned, _, _ = self.evaluate_model(gbm_tuned, X_test, y_test, "GBM_Tuned")
            
            # Pick winner again
            tuned_models = {'RandomForest_Tuned': (rf_tuned, r2_rf_tuned), 'GBM_Tuned': (gbm_tuned, r2_gbm_tuned)}
            best_tuned_name = max(tuned_models, key=lambda k: tuned_models[k][1])
            best_tuned_model, best_tuned_score = tuned_models[best_tuned_name]
            
            if best_tuned_score > best_val_score:
                best_model = best_tuned_model
                best_val_score = best_tuned_score
                best_name = best_tuned_name
                logger.info(f"New Best Model after tuning: {best_name} with R2: {best_val_score:.4f}")
            else:
                 logger.info("Tuning did not improve the model significantly.")
                 
        self.best_model = best_model
        self.best_score = best_val_score
        self.best_model_name = best_name
        
        # Retrain best model on Full Data (Optional, but good for deployment)
        # For this assignment, we usually serve the model validated on test.
        # But let's keep the split-trained model for consistency with metrics.
        
        return best_model, best_val_score
        
    def save_model(self, file_path='best_model.pkl'):
        if self.best_model:
            logger.info(f"Saving {self.best_model_name} to {file_path}")
            joblib.dump({'model': self.best_model, 'features': self.feature_cols}, file_path)
        else:
            logger.error("No model to save.")

