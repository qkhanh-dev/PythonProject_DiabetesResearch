import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

st.title("📈 THÔNG TIN MÔ HÌNH")

# Load model
model = joblib.load("models/best_model.pkl")
feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

st.subheader("Thông số mô hình")
st.write("**Thuật toán:** Random Forest Classifier")
st.write("**Số cây:** 200")
st.write("**Random State:** 42")

# Feature Importance
st.subheader("🎯 Độ quan trọng của các đặc trưng")
importances = model.named_steps['classifier'].feature_importances_
feat_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_imp = feat_imp.sort_values('Importance', ascending=False)

st.bar_chart(feat_imp.set_index('Feature'))

st.dataframe(feat_imp, use_container_width=True)