"""
Student Performance Prediction Project (Ultra Version)
----------------------------------------------------
Predicting student marks based on 11 behavioral and academic factors.

Features:
- Study Hours, Attendance, Sleep Hours
- Previous Marks, Screen Time, Participation, Stress Level
- Extracurriculars, Peer Influence, Tutoring, Internet Quality
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score

# 1. Generate Dataset
def generate_data(n_samples=800):
    np.random.seed(42)
    
    # Core Features
    study_hours = np.random.uniform(1, 12, n_samples)
    attendance = np.random.uniform(60, 100, n_samples)
    sleep_hours = np.random.uniform(4, 9, n_samples)
    prev_marks = np.random.uniform(40, 100, n_samples)
    screen_time = np.random.uniform(0, 10, n_samples)
    participation = np.random.uniform(50, 100, n_samples)
    stress_level = np.random.uniform(1, 10, n_samples)
    
    # Ultra Features
    extracurriculars = np.random.uniform(0, 10, n_samples)
    peer_influence = np.random.uniform(1, 10, n_samples) # 10 = most positive
    tutoring_hours = np.random.uniform(0, 5, n_samples)
    internet_quality = np.random.uniform(1, 10, n_samples)
    
    # Prediction Logic
    noise = np.random.normal(0, 2, n_samples)
    
    marks = (study_hours * 2.5) + \
            (attendance * 0.12) + \
            (sleep_hours * 0.8) + \
            (prev_marks * 0.25) + \
            (participation * 0.08) - \
            (screen_time * 1.2) - \
            (stress_level * 0.4) + \
            (extracurriculars * 0.3) + \
            (peer_influence * 0.8) + \
            (tutoring_hours * 2.0) + \
            (internet_quality * 0.5) + \
            noise + 5
    
    marks = np.clip(marks, 0, 100)
    
    df = pd.DataFrame({
        'Study_Hours': study_hours,
        'Attendance_Percentage': attendance,
        'Sleep_Hours': sleep_hours,
        'Previous_Marks': prev_marks,
        'Screen_Time': screen_time,
        'Class_Participation': participation,
        'Stress_Level': stress_level,
        'Extracurriculars': extracurriculars,
        'Peer_Influence': peer_influence,
        'Tutoring_Hours': tutoring_hours,
        'Internet_Quality': internet_quality,
        'Marks': marks
    })
    return df

def perform_eda(df):
    print("\n--- Correlation Heatmap Generated ---")
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, cmap='RdYlGn', fmt='.2f', linewidths=0.5)
    plt.title('Comprehensive Student Analytics Correlation')
    plt.show()

def get_grade(marks):
    if marks >= 90: return 'A+'
    elif marks >= 80: return 'A'
    elif marks >= 70: return 'B'
    elif marks >= 60: return 'C'
    elif marks >= 50: return 'D'
    else: return 'F'

def train_model():
    df = generate_data()
    
    features = [
        'Study_Hours', 'Attendance_Percentage', 'Sleep_Hours',
        'Previous_Marks', 'Screen_Time', 'Class_Participation', 'Stress_Level',
        'Extracurriculars', 'Peer_Influence', 'Tutoring_Hours', 'Internet_Quality'
    ]
    
    X = df[features]
    y = df['Marks']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_r2 = -float('inf')
    best_name = ""
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        r2 = r2_score(y_test, model.predict(X_test))
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_name = name
            
    # Calculate directional weights for the frontend optimizer
    directional_weights = {}
    if hasattr(best_model, 'coef_'):
        directional_weights = {f: float(w) for f, w in zip(features, best_model.coef_)}
    else:
        importances = best_model.feature_importances_
        correlations = df[features].corrwith(df['Marks'])
        directional_weights = {
            f: float(imp * (1 if correlations[f] >= 0 else -1) * 30) # Scale it up to act as a weight magnitude
            for f, imp in zip(features, importances)
        }
        
    return best_model, best_name, features, best_r2, directional_weights, df

def main():
    print("Initializing Student Performance Predictor...")
    model, model_name, features, r2, weights, df = train_model()
    
    print(f"\nAuto-selected Best Model: {model_name}")
    print(f"Prediction Accuracy (R2): {r2:.4f}")
    
    print("\n--- Command Line Interface ---")
    # Interactive loop for CLI
    try:
        user_input = {}
        for f in features:
            val = float(input(f"Enter {f.replace('_', ' ')}: "))
            user_input[f] = val
            
        pred = model.predict(pd.DataFrame([user_input]))[0]
        pred = np.clip(pred, 0, 100)
        
        print("\n" + "🎓" * 15)
        print(f"RESULTS FOR STUDENT PROFILE")
        print(f"Predicted Marks: {pred:.2f}%")
        print(f"Grade Assigned: {get_grade(pred)}")
        print("🎓" * 15)
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
