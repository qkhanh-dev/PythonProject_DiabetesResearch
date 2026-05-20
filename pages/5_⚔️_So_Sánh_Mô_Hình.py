import streamlit as st

st.title("⚔️ SO SÁNH NHIỀU MÔ HÌNH")

st.markdown("""
### Kết quả so sánh các mô hình Machine Learning

| Mô hình                    | Accuracy | Precision | Recall | F1-Score |
|---------------------------|----------|-----------|--------|----------|
| Random Forest (Best)      | 0.727    | 0.68      | 0.62   | 0.65     |
| Logistic Regression       | 0.770    | 0.75      | 0.58   | 0.66     |
| SVM                       | 0.765    | 0.74      | 0.60   | 0.66     |
| XGBoost                   | 0.740    | 0.70      | 0.65   | 0.67     |
| K-Nearest Neighbors       | 0.714    | 0.65      | 0.55   | 0.60     |
""")

st.info("**Mô hình Random Forest** đang được sử dụng trong trang Dự Đoán.")
st.caption("Bạn có thể train và so sánh thêm nhiều mô hình trong Notebook.")