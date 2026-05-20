import streamlit as st
import joblib
import os
import pandas as pd
from datetime import datetime, date

st.set_page_config(page_title="Dự Đoán Bệnh", layout="wide")

st.title("📊 DỰ ĐOÁN BỆNH TIỂU ĐƯỜNG")

# Kiểm tra model
if not os.path.exists("models/best_model.pkl"):
    st.error("❌ Model chưa được train! Hãy chạy: `python src/train_model.py`")
    st.stop()

model = joblib.load("models/best_model.pkl")

# Khởi tạo lịch sử
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

st.markdown("### Nhập thông tin bệnh nhân")

# ==================== THÔNG TIN CÁ NHÂN ====================
col1, col2, col3 = st.columns([2, 1.2, 0.8])

with col1:
    name = st.text_input("Họ và tên bệnh nhân", placeholder="Nguyễn Văn A")

with col2:
    # Mở rộng phạm vi ngày sinh
    birth_date = st.date_input(
        "Ngày sinh", 
        value=date(1990, 1, 1),           # Giá trị mặc định
        min_value=date(1940, 1, 1),       # Từ năm 1940
        max_value=date.today()            # Đến ngày hiện tại
    )

with col3:
    gender = st.selectbox("Giới tính", ["Nam", "Nữ", "Khác"])

# Tính tuổi tự động từ ngày sinh
if birth_date:
    age_calculated = datetime.now().year - birth_date.year
    st.info(f"**Tuổi tính theo ngày sinh:** {age_calculated} tuổi")

# ==================== CHỈ SỐ Y TẾ ====================
st.markdown("### Nhập chỉ số y tế")
col_a, col_b, col_c = st.columns(3)

with col_a:
    pregnancies = st.slider("Số lần mang thai", 0, 17, 3)
    glucose = st.slider("Glucose (mg/dL)", 0, 200, 110)
    blood_pressure = st.slider("Huyết áp (mm Hg)", 0, 122, 72)

with col_b:
    skin_thickness = st.slider("Độ dày da (mm)", 0, 99, 23)
    insulin = st.slider("Insulin (mu U/ml)", 0, 846, 30)
    bmi = st.slider("BMI", 10.0, 67.1, 32.0, 0.1)

with col_c:
    dpf = st.slider("Diabetes Pedigree Function", 0.0, 2.42, 0.47, 0.01)
    # Dùng tuổi tính từ ngày sinh hoặc cho chỉnh tay
    age = st.slider("Tuổi", 21, 90, age_calculated if birth_date else 33)

# Nút dự đoán
if st.button("🚀 Dự Đoán", type="primary", use_container_width=True):
    if not name.strip():
        st.warning("Vui lòng nhập tên bệnh nhân!")
    else:
        input_data = [[pregnancies, glucose, blood_pressure, skin_thickness, 
                       insulin, bmi, dpf, age]]
        
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        result_text = "Có nguy cơ mắc bệnh tiểu đường" if prediction == 1 else "Không có dấu hiệu mắc bệnh"
        
        # Lưu lịch sử
        st.session_state.prediction_history.append({
            "Thời gian": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "Họ tên": name,
            "Ngày sinh": birth_date,
            "Giới tính": gender,
            "Tuổi": age,
            "Glucose": glucose,
            "BMI": round(bmi, 2),
            "Kết quả": result_text,
            "Xác suất": f"{probability:.2%}"
        })
        
        # Hiển thị kết quả
        st.markdown("### 📌 KẾT QUẢ DỰ ĐOÁN")
        if prediction == 1:
            st.error(f"**{result_text.upper()}**")
            st.metric("Xác suất mắc bệnh", f"{probability:.2%}")
        else:
            st.success(f"**{result_text.upper()}**")
            st.metric("Xác suất mắc bệnh", f"{probability:.2%}")

# ====================== LỊCH SỬ DỰ ĐOÁN ======================
st.markdown("---")
st.subheader("📋 Lịch sử dự đoán")

if st.session_state.prediction_history:
    history_df = pd.DataFrame(st.session_state.prediction_history)
    st.dataframe(history_df, use_container_width=True, hide_index=True)
    
    col_del1, col_del2 = st.columns([1, 4])
    with col_del1:
        if st.button("🗑️ Xóa lịch sử"):
            st.session_state.prediction_history = []
            st.rerun()
else:
    st.info("Chưa có lịch sử dự đoán nào.")

st.caption("⚠️ Lịch sử chỉ lưu trong phiên hiện tại.")