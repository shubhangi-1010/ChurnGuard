# churnguard
This README provides an overview of the ChurnGuard project, a machine learning-based solution designed to predict customer churn and provide a user-friendly interface for data analysis.

## Project Overview
ChurnGuard is a full-stack application that leverages a trained machine learning model to identify at-risk customers. By analyzing historical data, it helps businesses take proactive measures to retain users.

The project is divided into a FastAPI backend and a web-based frontend.

## Project Structure
Plaintext
churnguard/
├── backend/
│   ├── main.py            # FastAPI server entry point
│   └── encoders.pkl       # Data preprocessing encoders
├── model/
│   ├── model.pkl          # Trained ML model (Random Forest/XGBoost)
│   ├── encoders.pkl       # Feature scaling and encoding files
│   └── feature_names.pkl  # List of features used during training
├── frontend/
│   ├── index.html         # Main dashboard UI
│   └── logo.png           # Project branding
└── requirements.txt       # Python dependencies
## Technical Stack
Backend: Python, FastAPI, Uvicorn.

Machine Learning: Scikit-learn, Pandas, NumPy (Pickled models).

Frontend: HTML5, CSS3, JavaScript (Vanilla).

## Getting Started
### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Installation
Clone the repository.

Install the required Python packages:

Bash
pip install fastapi uvicorn pandas scikit-learn


### ### 3. Running the Application
**Start the Backend Server:**
Navigate to the `backend` directory and run:
```bash
uvicorn main:app --reload
The API will be available at [http://127.0.0.1:8000](http://127.0.0.1:8000).

Open the Frontend:
Simply open churnguard/frontend/index.html in any modern web browser to access the dashboard.

## Features
Real-time Prediction: Input customer attributes via the web UI to get instant churn probability.

Data Consistency: Uses pre-saved encoders.pkl and feature_names.pkl to ensure input data matches the model's training format.

Lightweight UI: A clean, responsive dashboard for business users.

## How it Works
Data Processing: The backend receives customer data (e.g., tenure, monthly charges, contract type).

Transformation: Data is transformed using the saved encoders to handle categorical variables.

Inference: The model.pkl processes the data and returns a prediction.

Visualization: The frontend displays whether the customer is likely to churn and the confidence level of that prediction.

Name : Shubhangi Srivastava
