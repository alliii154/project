from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import os
from typing import Dict, Any

app = FastAPI(title="Student Dropout Prediction API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model resources
model = None
scaler = None
le = None

def load_resources():
    global model, scaler, le
    model_path = 'models/student_dropout_model.pkl'
    scaler_path = 'models/scaler.pkl'
    encoder_path = 'models/label_encoder.pkl'
    
    if os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(encoder_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        le = joblib.load(encoder_path)
        return True
    return False

# Load resources on startup
@app.on_event("startup")
async def startup_event():
    if not load_resources():
        print("Warning: Model files not found. Please ensure models are trained.")

class PredictionInput(BaseModel):
    cu2_approved: int
    cu2_grade: float
    cu2_enrolled: int
    tuition_fees: str  # "Yes" or "No"
    scholar: str  # "Yes" or "No"
    debtor: str  # "Yes" or "No"
    age: int
    gender: str  # "Male" or "Female"

@app.post("/predict")
async def predict(input_data: PredictionInput) -> Dict[str, Any]:
    if model is None or scaler is None or le is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Please train the model first.")
    
    # Convert inputs
    tuition_val = 1 if input_data.tuition_fees == "Yes" else 0
    scholar_val = 1 if input_data.scholar == "Yes" else 0
    debtor_val = 1 if input_data.debtor == "Yes" else 0
    gender_val = 1 if input_data.gender == "Male" else 0
    
    # Prepare input data (same as Streamlit app)
    data = {
        'Marital status': 1, 'Application mode': 1, 'Application order': 1, 'Course': 1,
        'Daytime/evening attendance': 1, 'Previous qualification': 1, 'Previous qualification (grade)': 120.0,
        'Nationality': 1, 'Mother\'s qualification': 1, 'Father\'s qualification': 1,
        'Mother\'s occupation': 1, 'Father\'s occupation': 1, 'Admission grade': 120.0,
        'Displaced': 0, 'Educational special needs': 0, 'Debtor': debtor_val,
        'Tuition fees up to date': tuition_val, 'Gender': gender_val, 'Scholar applicant': scholar_val,
        'Age at enrollment': input_data.age, 'International': 0, 
        'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': input_data.cu2_enrolled,
        'Curricular units 1st sem (evaluations)': 6, 'Curricular units 1st sem (approved)': input_data.cu2_approved,
        'Curricular units 1st sem (grade)': input_data.cu2_grade, 'Curricular units 1st sem (without evaluations)': 0,
        'Curricular units 2nd sem (credited)': 0, 'Curricular units 2nd sem (enrolled)': input_data.cu2_enrolled,
        'Curricular units 2nd sem (evaluations)': 6, 'Curricular units 2nd sem (approved)': input_data.cu2_approved,
        'Curricular units 2nd sem (grade)': input_data.cu2_grade, 'Curricular units 2nd sem (without evaluations)': 0,
        'Unemployment rate': 11.0, 'Inflation rate': 1.0, 'GDP': 1.0
    }
    
    input_df = pd.DataFrame([data])
    
    # Scale and predict
    input_scaled = scaler.transform(input_df)
    prediction_idx = model.predict(input_scaled)[0]
    prediction_label = le.inverse_transform([prediction_idx])[0]
    probabilities = model.predict_proba(input_scaled)[0]
    prob_val = probabilities[prediction_idx] * 100
    
    # Prepare response
    prob_dict = {cls: float(prob * 100) for cls, prob in zip(le.classes_, probabilities)}
    
    return {
        "prediction": prediction_label,
        "confidence": float(prob_val),
        "probabilities": prob_dict
    }

@app.get("/")
async def root():
    return {"message": "Student Dropout Prediction API", "status": "running"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)