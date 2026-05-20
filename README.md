# 🩺 HỆ THỐNG DỰ ĐOÁN BỆNH TIỂU ĐƯỜNG

**Đồ án cuối kỳ môn Ngôn ngữ lập trình Python**

Phân tích dữ liệu và xây dựng mô hình Machine Learning dự đoán bệnh tiểu đường trên bộ dữ liệu **Pima Indians Diabetes**.

---

## 🌟 Giới thiệu

Ứng dụng web giúp dự đoán nguy cơ mắc bệnh tiểu đường dựa trên các chỉ số y tế. Được xây dựng bằng **Streamlit** kết hợp với thuật toán **Random Forest**, hỗ trợ phân tích dữ liệu trực quan và lưu lịch sử dự đoán.

### ✨ Tính năng chính
- Phân tích dữ liệu chi tiết (EDA) với nhiều biểu đồ
- Dự đoán bệnh tiểu đường với giao diện thân thiện
- Nhập thông tin cá nhân (tên, ngày sinh, giới tính)
- Lưu lịch sử dự đoán vào file CSV
- Đánh giá mô hình và Feature Importance
- So sánh nhiều mô hình Machine Learning

---

## 🛠 Công nghệ sử dụng

- **Ngôn ngữ**: Python 3.12
- **Giao diện**: Streamlit
- **Machine Learning**: Scikit-learn (Random Forest)
- **Xử lý dữ liệu**: Pandas, NumPy
- **Trực quan hóa**: Plotly, Seaborn, Matplotlib
- **Lưu trữ**: Joblib (model), CSV (lịch sử)

---
## 🌟 Sinh viên thực hiện

### 1. Cao Nguyễn Quốc Khánh
### 2. Nguyễn Châu Hoàng Khang
### 3. Nguyễn Khải Hoàng
### 4. Vũ Hoàng Huy

## 📋 Cài đặt và Chạy dự án

### 1. Clone repository
```bash
git clone https://github.com/qkhanh-dev/PythonProject_DiabetesResearch
cd PythonProject_DiabetesResearch
```

### 2. Cài thư viện (chỉ cần chạy lệnh lần đầu tiên)
```bash
pip install -r requirements.txt
```

### 3. Train mô hình (chỉ cần chạy lệnh lần đầu tiên)
```bash
python src/train_model.py
```

### 4. Chạy Streamlit để xem giao diện 
```bash
streamlit run Home.py
```

## 📋 Các lệnh Git để lấy code và cập nhật code
### 1. Clone code từ github về máy:
```bash
git clone https://github.com/qkhanh-dev/PythonProject_DiabetesResearch
cd PythonProject_DiabetesResearch
```
### 2. Lấy code mới nhất từ GitHub
```
git pull origin main
```
### 3. Kiểm tra các file đã thay đổi
```
git status
```
### 4. Thêm tất cả thay đổi vào Git
```
git add .
```
### 5. Commit thay đổi
```
git commit -m "Mô tả thay đổi của bạn"
```
### 6. Đẩy code lên GitHub
```
git push origin main
```
