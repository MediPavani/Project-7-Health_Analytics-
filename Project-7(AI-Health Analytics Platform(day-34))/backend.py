from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
import joblib
import uvicorn
import numpy as np

app = FastAPI()

# Load models & scalers
diabetes_model = tf.keras.models.load_model("diabetes_model.h5")
diabetes_scaler = joblib.load("diabetes_model_scaler.pkl")

heart_model = tf.keras.models.load_model("heart_model.h5")
heart_scaler = joblib.load("heart_model_scaler.pkl")

class PredictRequest(BaseModel):
    model_type: str
    features: list

@app.post("/predict/")
def predict(data: PredictRequest):
    if data.model_type == "diabetes":
        model = diabetes_model
        scaler = diabetes_scaler
    elif data.model_type == "heart":
        model = heart_model
        scaler = heart_scaler
    else:
        return {"error": "Invalid model type"}

    X_scaled = scaler.transform([data.features])
    pred_prob = model.predict(X_scaled)[0][0]
    risk = round(float(pred_prob) * 100, 2)

    if risk > 50:
        advice = "High risk. Consult a doctor immediately."
    else:
        advice = "Low risk. Maintain a healthy lifestyle."

    return {"risk": f"{risk}%", "advice": advice}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
