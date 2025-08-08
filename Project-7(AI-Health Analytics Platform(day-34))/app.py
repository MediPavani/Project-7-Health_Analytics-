import streamlit as st
import requests

st.title("🩺 Digital Health Intelligence Platform")

model_choice = st.selectbox("Select Model", ["diabetes", "heart"])

if model_choice == "diabetes":
    st.subheader("Enter Diabetes Patient Data")
    features_list = [
        st.number_input("Pregnancies", min_value=0, max_value=20),
        st.number_input("Glucose", min_value=0),
        st.number_input("Blood Pressure", min_value=0),
        st.number_input("Skin Thickness", min_value=0),
        st.number_input("Insulin", min_value=0),
        st.number_input("BMI", min_value=0.0, format="%.1f"),
        st.number_input("Diabetes Pedigree Function", min_value=0.0, format="%.3f"),
        st.number_input("Age", min_value=0, max_value=120)
    ]

elif model_choice == "heart":
    st.subheader("Enter Heart Disease Patient Data")
    features_list = [
        st.number_input("Age", min_value=0, max_value=120),
        st.number_input("Sex (1=Male, 0=Female)", min_value=0, max_value=1),
        st.number_input("Chest Pain Type (0-3)", min_value=0, max_value=3),
        st.number_input("Resting Blood Pressure", min_value=0),
        st.number_input("Cholesterol", min_value=0),
        st.number_input("Fasting Blood Sugar (>120mg/dl) (1=True,0=False)", min_value=0, max_value=1),
        st.number_input("Rest ECG (0-2)", min_value=0, max_value=2),
        st.number_input("Max Heart Rate", min_value=0),
        st.number_input("Exercise Induced Angina (1=Yes, 0=No)", min_value=0, max_value=1),
        st.number_input("Oldpeak (ST depression)", min_value=0.0, format="%.1f"),
        st.number_input("Slope (0-2)", min_value=0, max_value=2),
        st.number_input("CA (0-4)", min_value=0, max_value=4),
        st.number_input("Thal (1-3)", min_value=1, max_value=3)
    ]

if st.button("Predict"):
    try:
        resp = requests.post("http://127.0.0.1:8000/predict/", json={
            "model_type": model_choice,
            "features": features_list
        })
        if resp.status_code == 200:
            result = resp.json()
            st.success(f"Risk Score: {result['risk']}")
            st.info(f"Recommendation: {result['advice']}")
        else:
            st.error(f"Error: {resp.text}")
    except Exception as e:
        st.error(f"Error: {str(e)}")
