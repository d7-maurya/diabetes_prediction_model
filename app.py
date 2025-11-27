# app.py
# Flask backend for diabetes progression prediction

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend-backend communication

# Load the trained model
with open('diabetes_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load model information
with open('model_info.pkl', 'rb') as f:
    model_info = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Extract features in correct order
        features = [
            float(data.get('age', 0)),
            float(data.get('sex', 0)),
            float(data.get('bmi', 0)),
            float(data.get('bp', 0)),
            float(data.get('s1', 0)),
            float(data.get('s2', 0)),
            float(data.get('s3', 0)),
            float(data.get('s4', 0)),
            float(data.get('s5', 0)),
            float(data.get('s6', 0))
        ]

        # Make prediction
        input_array = np.array([features])
        prediction = model.predict(input_array)[0]

        # Interpret result
        if prediction < 100:
            risk_level = "Low"
            color = "green"
        elif prediction < 175:
            risk_level = "Moderate"
            color = "orange"
        else:
            risk_level = "High"
            color = "red"

        return jsonify({
            'success': True,
            'prediction': round(prediction, 2),
            'risk_level': risk_level,
            'color': color
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/api/model-info', methods=['GET'])
def get_model_info():
    return jsonify({
        'success': True,
        'features': model_info['feature_names'],
        'coefficients': model_info['coefficients'],
        'intercept': model_info['intercept'],
        'performance': model_info['performance']
    })

if __name__ == '__main__':
    print("="*60)
    print("DIABETES PROGRESSION PREDICTION API")
    print("="*60)
    print("Server starting at http://localhost:5000")
    print("API Endpoints:")
    print("  POST /api/predict - Make prediction")
    print("  GET  /api/model-info - Get model information")
    print("="*60)
    app.run(debug=True, port=5000)
