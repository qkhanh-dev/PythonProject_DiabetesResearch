import pandas as pd
import joblib

def load_model():
    return joblib.load('models/best_model.pkl')

def predict_diabetes(input_data):
    model = load_model()
    prediction = model.predict([input_data])
    probability = model.predict_proba([input_data])[0][1]
    return prediction[0], probability