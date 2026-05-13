import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page config
st.set_page_config(page_title="Student Dropout Prediction", layout="wide")

def load_resources():
    model_path = 'models/student_dropout_model.pkl'
    scaler_path = 'models/scaler.pkl'
    encoder_path = 'models/label_encoder.pkl'
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        le = joblib.load(encoder_path)
        return model, scaler, le
    return None, None, None

def main():
    st.title("🎓 Student Dropout & Academic Success Predictor")
    st.markdown("""
    This application predicts whether a student will **Graduate**, **Enroll**, or **Dropout** 
    based on their academic and demographic details.
    """)
    
    model, scaler, le = load_resources()
    
    if model is None:
        st.error("Model files not found! Please run 'python main.py' first to train the models.")
        return

    st.sidebar.header("Student Information")
    
    # Input groups
    with st.sidebar:
        st.subheader("Academic Info (2nd Sem)")
        cu2_approved = st.number_input("Units Approved (2nd Sem)", 0, 30, 5)
        cu2_grade = st.number_input("Grade (2nd Sem)", 0.0, 20.0, 12.0)
        cu2_enrolled = st.number_input("Units Enrolled (2nd Sem)", 0, 30, 6)
        
        st.subheader("Financial Status")
        tuition_fees = st.selectbox("Tuition Fees up to date?", ["No", "Yes"])
        tuition_val = 1 if tuition_fees == "Yes" else 0
        
        scholar = st.selectbox("Scholar applicant?", ["No", "Yes"])
        scholar_val = 1 if scholar == "Yes" else 0
        
        debtor = st.selectbox("Is Debtor?", ["No", "Yes"])
        debtor_val = 1 if debtor == "Yes" else 0

        st.subheader("Demographics")
        age = st.slider("Age at Enrollment", 17, 70, 20)
        gender = st.selectbox("Gender", ["Female", "Male"])
        gender_val = 1 if gender == "Male" else 0

    # Prepare inputs for prediction
    # Note: The model expects 36 features in the specific order
    # To keep this simple yet functional, we use a template row and update key features
    
    # Sample template (mean/mode values)
    input_data = {
        'Marital status': 1, 'Application mode': 1, 'Application order': 1, 'Course': 1,
        'Daytime/evening attendance': 1, 'Previous qualification': 1, 'Previous qualification (grade)': 120.0,
        'Nationality': 1, 'Mother\'s qualification': 1, 'Father\'s qualification': 1,
        'Mother\'s occupation': 1, 'Father\'s occupation': 1, 'Admission grade': 120.0,
        'Displaced': 0, 'Educational special needs': 0, 'Debtor': debtor_val,
        'Tuition fees up to date': tuition_val, 'Gender': gender_val, 'Scholar applicant': scholar_val,
        'Age at enrollment': age, 'International': 0, 
        'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': cu2_enrolled,
        'Curricular units 1st sem (evaluations)': 6, 'Curricular units 1st sem (approved)': cu2_approved,
        'Curricular units 1st sem (grade)': cu2_grade, 'Curricular units 1st sem (without evaluations)': 0,
        'Curricular units 2nd sem (credited)': 0, 'Curricular units 2nd sem (enrolled)': cu2_enrolled,
        'Curricular units 2nd sem (evaluations)': 6, 'Curricular units 2nd sem (approved)': cu2_approved,
        'Curricular units 2nd sem (grade)': cu2_grade, 'Curricular units 2nd sem (without evaluations)': 0,
        'Unemployment rate': 11.0, 'Inflation rate': 1.0, 'GDP': 1.0
    }
    
    input_df = pd.DataFrame([input_data])
    
    if st.button("Predict Student Outcome"):
        # Scale and predict
        input_scaled = scaler.transform(input_df)
        prediction_idx = model.predict(input_scaled)[0]
        prediction_label = le.inverse_transform([prediction_idx])[0]
        probabilities = model.predict_proba(input_scaled)[0]
        prob_val = probabilities[prediction_idx] * 100
        
        # Display Result
        st.divider()
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction_label == 'Dropout':
                st.error(f"### Predicted: {prediction_label}")
            elif prediction_label == 'Enrolled':
                st.warning(f"### Predicted: {prediction_label}")
            else:
                st.success(f"### Predicted: {prediction_label}")
                
            st.metric("Confidence", f"{prob_val:.1f}%")
            
        with col2:
            st.subheader("Probability Distribution")
            prob_df = pd.DataFrame({
                'Status': le.classes_,
                'Probability (%)': probabilities * 100
            })
            st.bar_chart(prob_df.set_index('Status'))
            
        st.info("Top contributing factors: Curricular units approved, Tuition fees status, and Age at enrollment.")

if __name__ == "__main__":
    main()
