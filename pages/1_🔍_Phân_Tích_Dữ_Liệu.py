import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

st.set_page_config(page_title="Phân Tích Dữ Liệu", layout="wide")
st.title("🔍 PHÂN TÍCH CHI TIẾT BỘ DỮ LIỆU PIMA INDIANS DIABETES")

# Load data
@st.cache_data
def load_data():
    return pd.read_csv('data/diabetes.csv')

df = load_data()

# Tabs để phân tích chuyên sâu
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Tổng quan dữ liệu", 
    "📊 Phân bố các biến", 
    "🔗 Tương quan & Heatmap",
    "📦 So sánh theo Outcome",
    "📈 Biểu đồ nâng cao"
])

with tab1:
    st.subheader("Tổng quan bộ dữ liệu")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Số mẫu", df.shape[0])
    col2.metric("Số đặc trưng", df.shape[1])
    col3.metric("Số người bị tiểu đường", df['Outcome'].sum())
    col4.metric("Tỷ lệ bị tiểu đường (%)", f"{df['Outcome'].mean()*100:.2f}%")
    
    st.dataframe(df.head(10), use_container_width=True)
    st.write("**Thống kê mô tả:**")
    st.dataframe(df.describe(), use_container_width=True)

with tab2:
    st.subheader("Phân bố của từng biến")
    cols = df.columns[:-1]  # loại Outcome
    for i in range(0, len(cols), 2):
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df, x=cols[i], color="Outcome", nbins=30, 
                             title=f"Phân bố {cols[i]}", marginal="box")
            st.plotly_chart(fig, use_container_width=True)
        if i+1 < len(cols):
            with col2:
                fig = px.histogram(df, x=cols[i+1], color="Outcome", nbins=30,
                                 title=f"Phân bố {cols[i+1]}", marginal="box")
                st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Ma trận tương quan")
    corr = df.corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax)
    st.pyplot(fig)
    
    st.subheader("Top đặc trưng tương quan với Outcome")
    corr_outcome = corr['Outcome'].sort_values(ascending=False)
    st.bar_chart(corr_outcome.drop('Outcome'))

with tab4:
    st.subheader("So sánh đặc trưng giữa người bị và không bị tiểu đường")
    
    features = ['Glucose', 'BMI', 'Age', 'Insulin', 'BloodPressure', 'Pregnancies']
    for feature in features:
        col1, col2 = st.columns([3, 1])
        with col1:
            fig = px.box(df, x="Outcome", y=feature, color="Outcome",
                        title=f"{feature} theo Outcome")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.write(f"**{feature}**")
            st.write(df.groupby('Outcome')[feature].describe())

with tab5:
    st.subheader("Biểu đồ nâng cao")
    
    # Pairplot mẫu (chọn 4 cột quan trọng)
    st.write("**Mối quan hệ giữa các biến chính**")
    fig = px.scatter_matrix(df, dimensions=['Glucose', 'BMI', 'Age', 'Insulin'],
                           color='Outcome', title="Scatter Matrix")
    st.plotly_chart(fig, use_container_width=True)
    
    # Glucose vs BMI
    fig = px.scatter(df, x='Glucose', y='BMI', color='Outcome',
                    title="Glucose vs BMI theo Outcome", trendline="ols")
    st.plotly_chart(fig, use_container_width=True)