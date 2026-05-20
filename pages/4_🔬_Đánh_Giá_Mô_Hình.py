import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt

st.title("🔬 ĐÁNH GIÁ MÔ HÌNH")

# Load data and model
df = pd.read_csv('data/diabetes.csv')
X = df.drop('Outcome', axis=1)
y = df['Outcome']
model = joblib.load("models/best_model.pkl")

# Dự đoán trên tập test (đơn giản)
y_pred = model.predict(X)

st.subheader("Confusion Matrix")
cm = confusion_matrix(y, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
st.pyplot(fig)

st.subheader("Báo cáo phân loại")
report = classification_report(y, y_pred, output_dict=True)
st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

st.metric("Accuracy", f"{model.score(X, y):.4f}")