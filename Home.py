import streamlit as st

st.set_page_config(page_title="Dự Đoán Bệnh Tiểu Đường", layout="wide")

st.title("🩺 XÂY DỰNG MÔ HÌNH DỰ ĐOÁN BỆNH TIỂU ĐƯỜNG")
st.subheader("Pima Indians Diabetes Dataset")

st.markdown("""
### Chào mừng bạn đến với ứng dụng dự đoán bệnh tiểu đường!
Ứng dụng này được xây dựng bằng **Streamlit** + **Machine Learning** trên bộ dữ liệu Pima Indians.

**Chọn mục từ menu bên trái:**
- Phân tích dữ liệu
- Dự đoán bệnh
- Thông tin mô hình
- Thông tin đồ án
""")

st.info("Trước khi chạy lần đầu, hãy chạy file `src/train_model.py` để train model!")