# GradeLyse Analytics Dashboard

An end-to-end Machine Learning web application designed to predict and optimize student academic performance based on 11 behavioral and environmental factors.

## Overview
This project leverages Scikit-Learn to build predictive models and a Flask REST API to serve a modern, glassmorphic HTML/JS frontend. It was built from scratch to demonstrate full-stack data science capabilities, bridging the gap between raw data analysis and user-facing actionable insights.

### Key Features
- **Multi-Model Evaluation Engine:** On startup, the backend automatically trains Linear Regression, Random Forest, and Gradient Boosting models, dynamically selecting the one with the highest R² accuracy.
- **Real-Time Forecasting:** Interactive UI sliders instantly query the Flask API to predict academic scores.
- **Target Mark Optimizer:** A custom optimization algorithm that dynamically pulls model coefficients/feature importances to calculate exactly which habits a student needs to change to reach their target grade.
- **PDF Report Generation:** The frontend utilizes `html2pdf.js` to render high-resolution A4 analytics reports directly in the browser.

## Technologies Used
- **Backend:** Python, Flask, Flask-CORS
- **Machine Learning:** Scikit-Learn, Pandas, NumPy
- **Frontend:** Vanilla HTML, CSS (Custom Design System), JavaScript
- **Visualizations:** Chart.js
- **Export:** html2pdf.js

## Local Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/student-marks-prediction.git
   cd student-marks-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the API Server**
   ```bash
   python3 app.py
   ```
   The application will boot up, train the models in-memory, and expose the dashboard at `http://localhost:8000`.

## Methodology
The core dataset is synthetically generated using `numpy`, mapping 11 features (such as Study Hours, Screen Time, and Peer Influence) to a target `Marks` variable. The system applies Pearson correlation to extract directional impacts from tree-based models, ensuring the frontend Optimizer Engine can correctly advise whether to *increase* or *decrease* a specific habit.
