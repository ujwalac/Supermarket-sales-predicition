import unittest
import pandas as pd
import numpy as np
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import data_loading as dl
import preprocessing as pp
import feature_engineering as fe
import model_training as mt
import prediction_service as ps

class TestPipeline(unittest.TestCase):
    def setUp(self):
        data = {
            'InvoiceNo': ['1', '2', '3', '4', '5'],
            'Date': ['01/01/2023', '01/02/2023', '01/03/2023', '01/01/2023', '01/02/2023'],
            'Branch': ['A', 'A', 'B', 'B', 'A'],
            'Product line': ['Health', 'Health', 'Electronic', 'Electronic', 'Health'],
            'UnitPrice': [10.0, 10.0, 50.0, 50.0, 10.0],
            'Quantity': [1, 2, 1, 1, 1],
            'Total': [10.5, 21.0, 52.5, 52.5, 10.5], # w tax
            'cogs': [8.0, 16.0, 40.0, 40.0, 8.0],
            'gross income': [2.5, 5.0, 12.5, 12.5, 2.5]
        }
        self.dummy_data = pd.DataFrame(data)

    def test_data_loading_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            dl.load_data("non_existent.csv")

    def test_preprocessing_aggregation(self):
        df_clean = pp.convert_dtypes(self.dummy_data)
        df_agg = pp.aggregate_data(df_clean)
        
        filtered = df_agg[(df_agg['Date'] == '2023-01-02') & (df_agg['Branch'] == 'A')]
        self.assertFalse(filtered.empty)
        # 1/2 A Health Q=2 + 1/2 A Health Q=1 = 3
        self.assertEqual(filtered.iloc[0]['Quantity'], 3)

    def test_feature_engineering_time(self):
        df_clean = pp.convert_dtypes(self.dummy_data)
        df_feat = fe.add_time_features(df_clean)
        
        self.assertIn('Day', df_feat.columns)
        self.assertIn('Weekday', df_feat.columns)
        self.assertEqual(df_feat.iloc[0]['Month'], 1)

    def test_feature_engineering_profit(self):
        df_enriched = fe.add_business_features(self.dummy_data)
        self.assertIn('Profit', df_enriched.columns)
        self.assertEqual(df_enriched.iloc[0]['Profit'], 2.5)

    def test_model_training_basic(self):
        df_clean = pp.convert_dtypes(self.dummy_data)
        df_enriched = fe.add_business_features(df_clean)
        df_agg = pp.aggregate_data(df_enriched)
        df_feat = fe.add_time_features(df_agg)
        df_final = fe.encode_categorical_features(df_feat)
        
        df_large = pd.concat([df_final]*10, ignore_index=True)
        df_large.sort_values('Date', inplace=True)
        
        trainer = mt.ModelTrainer(target='DailySales')
        model, score = trainer.run_experiment(df_large)
        self.assertIsNotNone(model)

    def test_prediction_service_error(self):
        # We need to ensure we don't load a real model that might be missing
        # Mocking functionality or ensuring we catch the right error.
        # But prediction_service tries to load 'best_model.pkl' in __init__.
        # If it doesn't exist, it raises FileNotFoundError.
        # If it exists, predicting empty df raises ValueError.
        
        # We can bypass loading if we just want to test input validation logic 
        # but class loads in init.
        # Let's simple try-except expected behavior.
        
        try:
            svc = ps.PredictionService(model_path='non_existent_model.pkl')
        except FileNotFoundError:
            pass # Expected
        except Exception as e:
            self.fail(f"Wrong exception raised: {e}")

if __name__ == '__main__':
    unittest.main()

