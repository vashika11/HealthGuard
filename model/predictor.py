import joblib
import numpy as np

model = joblib.load("model/health_model.pkl")

def predict_health_risk(data):
    features = np.array([[
        float(data["age"]),
        float(data["bmi"]),
        float(data["blood_pressure"]),
        float(data["cholesterol"]),
        float(data["glucose"])
    ]])

    prediction = model.predict(features)[0]

    return "Low Risk" if prediction == 0 else "Medium Risk" if prediction == 1 else "High Risk"
