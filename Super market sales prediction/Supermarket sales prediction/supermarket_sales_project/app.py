from flask import Flask, render_template, send_from_directory, jsonify, request
import pandas as pd
from prediction_service import PredictionService
import json
import os

app = Flask(__name__)

# Paths to generated artifacts
METRICS_PATH = os.path.join('outputs', 'evaluation.json')
REPORT_PATH = os.path.join('outputs', 'business_report.txt')
STATIC_IMG_DIR = os.path.join('outputs')

# Global service instance
service = None

def get_service():
    global service
    if service is None:
        service = PredictionService()
    return service

def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return {}

@app.route('/')
def index():
    metrics = load_metrics()
    return render_template('index.html', metrics=metrics)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    if request.method == 'POST':
        try:
            date = request.form['date']
            branch = request.form['branch']
            product_line = request.form['product_line']
            
            # Create DataFrame for prediction
            input_df = pd.DataFrame([{
                'Date': date,
                'Branch': branch,
                'Product line': product_line
            }])
            
            # Get prediction
            svc = get_service()
            result_df = svc.predict_sales(input_df)
            prediction = result_df.iloc[0].to_dict()
            
        except Exception as e:
            prediction = {'error': str(e)}
            
    return render_template('predict.html', prediction=prediction)

@app.route('/report')
def report():
    return send_from_directory('outputs', 'business_report.txt', as_attachment=True)

@app.route('/model')
def model():
    return send_from_directory('.', 'best_model.pkl', as_attachment=True)

@app.route('/images/<path:filename>')
def images(filename):
    return send_from_directory(STATIC_IMG_DIR, filename)

if __name__ == '__main__':
    print("Starting Supermarket Sales Dashboard on port 5001...")
    app.run(debug=True, port=5001)
