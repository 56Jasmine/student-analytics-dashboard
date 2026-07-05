from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
from student_performance_prediction import train_model, get_grade

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

print("--------------------------------------------------")
print("Training Machine Learning models on startup...")
model, model_name, features, r2, directional_weights, df = train_model()
print(f"Auto-selected Best Model: {model_name}")
print(f"Model trained successfully! R2 Score: {r2:.4f}")
print("--------------------------------------------------")

@app.route('/')
def index():
    return send_file('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Takes input features from the frontend and returns ML prediction."""
    try:
        data = request.json
        input_data = {}
        
        # Mapping from frontend slider IDs to backend DataFrame feature names
        mapping = {
            'study': 'Study_Hours',
            'att': 'Attendance_Percentage',
            'sleep': 'Sleep_Hours',
            'prev': 'Previous_Marks',
            'screen': 'Screen_Time',
            'part': 'Class_Participation',
            'stress': 'Stress_Level',
            'extra': 'Extracurriculars',
            'peer': 'Peer_Influence',
            'tut': 'Tutoring_Hours',
            'net': 'Internet_Quality'
        }
        
        for frontend_id, backend_f in mapping.items():
            if frontend_id in data:
                input_data[backend_f] = float(data[frontend_id])
            else:
                return jsonify({'error': f'Missing feature {frontend_id}'}), 400
                
        # Create a single row DataFrame in the correct feature order
        df_input = pd.DataFrame([input_data])[features]
        
        # Make the prediction
        pred = model.predict(df_input)[0]
        pred = float(np.clip(pred, 0, 100))
        
        return jsonify({
            'predicted_marks': pred,
            'grade': get_grade(pred)
        })
    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/weights', methods=['GET'])
def weights():
    """Returns the directional weights so the frontend Optimizer can calculate impact."""
    try:
        return jsonify(directional_weights)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting GradeLyse API Server on http://localhost:8000")
    app.run(port=8000, debug=True)
