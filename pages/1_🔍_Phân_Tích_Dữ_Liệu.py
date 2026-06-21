import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_selection import chi2

st.set_page_config(page_title="Phân Tích Dữ Liệu", layout="wide")
st.title("🔍 PHÂN TÍCH CHI TIẾT BỘ DỮ LIỆU PIMA INDIANS DIABETES")

# ====================== ĐƯỜNG DẪN FILE ======================
original_file = 'data/diabetes.csv'
cleaned_file = 'data/diabetes_cleaned.csv'

# ====================== LOAD DATA ======================
@st.cache_data
def load_data():
    if os.path.exists(cleaned_file):
        return pd.read_csv(cleaned_file)
    else:
        return pd.read_csv(original_file)

with st.spinner("🔄 Đang tải dữ liệu..."):
    df = load_data()

st.success("✅ Tải dữ liệu thành công!" + (" (Đã dùng file đã tiền xử lý)" if os.path.exists(cleaned_file) else ""))

# ====================== TABS ======================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📋 Tổng quan dữ liệu", 
    "📊 Phân bố các biến", 
    "🛠️ Tiền xử lý dữ liệu",
    "🔗 Tương quan & Heatmap",
    "📦 So sánh chuyên sâu",
    "📈 Biểu đồ nâng cao"
])

# ====================== TAB 1 ======================
with tab1:
    st.subheader("Tổng quan bộ dữ liệu")
    st.markdown("**Bộ dữ liệu gồm 768 bệnh nhân nữ người Mỹ gốc Pima ≥ 21 tuổi, với 8 biến đầu vào và biến Outcome (0: không tiểu đường, 1: tiểu đường).**")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Số mẫu", df.shape[0])
    col2.metric("Số đặc trưng", df.shape[1])
    col3.metric("Số người bị tiểu đường", int(df['Outcome'].sum()))
    col4.metric("Tỷ lệ bị tiểu đường (%)", f"{df['Outcome'].mean()*100:.2f}%")
    
    st.dataframe(df.head(10), use_container_width=True)
    st.write("**Thống kê mô tả:**")
    st.dataframe(df.describe().round(2), use_container_width=True)

    # ==================== HỆ THỐNG CHẤM ĐIỂM NGUY CƠ ====================
    st.markdown("---")
    st.subheader("📊 Hệ thống chấm điểm nguy cơ tiểu đường")
    st.markdown("**Dựa trên kết quả phân tích Odds Ratio, một hệ thống chấm điểm nguy cơ tiểu đường đã được xây dựng.**")

    # ==================== BẢNG CHẤM ĐIỂM ====================
    st.markdown("**Bảng chấm điểm theo các yếu tố nguy cơ**")
    
    risk_factors = {
        "Yếu tố nguy cơ": ["Glucose", "Insulin", "Pregnancies", "Age", "BMI", 
                          "DiabetesPedigreeFunction", "SkinThickness", "BloodPressure"],
        "Ngưỡng": [">= 126", ">= 166", ">= 4", ">= 45", ">= 35", 
                  ">= 0.5", ">= 30", ">= 90"],
        "Điểm": [3, 2, 1, 1, 1, 1, 1, 1]
    }
    
    df_risk = pd.DataFrame(risk_factors)
    
    # Sửa lỗi hiển thị >= bằng st.dataframe
    st.dataframe(
        df_risk.style.set_properties(**{
            'text-align': 'left',
            'white-space': 'pre'
        }),
        use_container_width=True,
        hide_index=True
    )
    
    # Nút tải file CSV
    csv_risk = df_risk.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Tải bảng chấm điểm (.csv)",
        data=csv_risk,
        file_name="Bang_cham_diem_nguy_co_tieu_duong.csv",
        mime="text/csv"
    )

    # ==================== TÍNH TOÁN ĐỘNG NGUY CƠ ====================
    df_score = df.copy()
    df_score['Risk_Score'] = 0
    
    df_score['Risk_Score'] += (df_score['Glucose'] >= 126).astype(int) * 3
    df_score['Risk_Score'] += (df_score['Insulin'] >= 166).astype(int) * 2
    df_score['Risk_Score'] += (df_score['Pregnancies'] >= 4).astype(int) * 1
    df_score['Risk_Score'] += (df_score['Age'] >= 45).astype(int) * 1
    df_score['Risk_Score'] += (df_score['BMI'] >= 35).astype(int) * 1
    df_score['Risk_Score'] += (df_score['DiabetesPedigreeFunction'] >= 0.5).astype(int) * 1
    df_score['Risk_Score'] += (df_score['SkinThickness'] >= 30).astype(int) * 1
    df_score['Risk_Score'] += (df_score['BloodPressure'] >= 90).astype(int) * 1

    # Phân loại mức nguy cơ
    bins = [-1, 3, 6, 9, float('inf')]
    labels = ['Nguy cơ thấp (0-3)', 'Nguy cơ vừa (4-6)', 
              'Nguy cơ cao (7-9)', 'Nguy cơ rất cao (≥10)']
    
    df_score['Risk_Level'] = pd.cut(df_score['Risk_Score'], bins=bins, labels=labels)

    # Tính toán thống kê
    risk_summary = df_score.groupby('Risk_Level').agg(
        So_benh_nhan=('Outcome', 'size'),
        So_mac_benh=('Outcome', 'sum'),
        Ty_le_mac_benh=('Outcome', 'mean')
    ).reset_index()

    risk_summary['Ty_le_mac_benh'] = (risk_summary['Ty_le_mac_benh'] * 100).round(2)

    # Hiển thị bảng phân loại (sửa hiển thị số thập phân)
    st.markdown("**Bảng phân loại mức nguy cơ bệnh**")
    display_table = risk_summary[['Risk_Level', 'Ty_le_mac_benh', 'So_benh_nhan']].copy()
    display_table.columns = ["Mức nguy cơ", "Tỷ lệ mắc bệnh (%)", "Số bệnh nhân"]
    
    st.dataframe(
        display_table.style.format({"Tỷ lệ mắc bệnh (%)": "{:.2f}"}).set_properties(**{'text-align': 'center'}),
        use_container_width=True,
        hide_index=True
    )

    # ==================== NHẬN XÉT TỰ ĐỘNG ====================
    st.subheader("Nhận xét và phân tích")
    
    low = risk_summary.iloc[0]
    medium = risk_summary.iloc[1]
    high = risk_summary.iloc[2]
    very_high = risk_summary.iloc[3]

    st.markdown(f"""
    Kết quả phân loại cho thấy **tỷ lệ mắc bệnh tăng rõ rệt theo mức điểm nguy cơ**, chứng minh hiệu quả của hệ thống chấm điểm.

    - **Nguy cơ thấp (0-3)**: Tỷ lệ mắc bệnh rất thấp (**{low['Ty_le_mac_benh']:.2f}%**), phù hợp cho sàng lọc ban đầu.
    - **Nguy cơ vừa (4-6)**: Bắt đầu xuất hiện nguy cơ rõ rệt (**{medium['Ty_le_mac_benh']:.2f}%**), cần tư vấn phòng ngừa.
    - **Nguy cơ cao (7-9)**: Gần một nửa số bệnh nhân mắc bệnh (**{high['Ty_le_mac_benh']:.2f}%**).
    - **Nguy cơ rất cao (≥10)**: Hơn **2/3** số bệnh nhân mắc bệnh (**{very_high['Ty_le_mac_benh']:.2f}%**), cần can thiệp y tế sớm.
    """)

    st.markdown("**Đánh giá tổng quát**")
    st.markdown(f"""
    Tỷ lệ mắc bệnh tăng theo xu hướng: **{low['Ty_le_mac_benh']:.2f}% → {medium['Ty_le_mac_benh']:.2f}% → {high['Ty_le_mac_benh']:.2f}% → {very_high['Ty_le_mac_benh']:.2f}%**  

    Điều này cho thấy mô hình phân loại có **tính nhất quán cao** và **khả năng dự đoán tốt**.
    """)
    
# ====================== TAB 2 ======================
with tab2:
    st.subheader("Phân bố của từng biến")
    st.markdown("**Histogram và boxplot cho thấy phân bố của từng biến, màu sắc phân biệt theo Outcome giúp quan sát sự khác biệt giữa hai nhóm.**")
    
    cols = df.columns[:-1]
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

# ====================== TAB 3: TIỀN XỬ LÝ ======================
with tab3:
    st.subheader("🛠️ Tiền xử lý dữ liệu")
    st.markdown("**Các bước tiền xử lý giúp làm sạch dữ liệu, xử lý giá trị 0 bất thường và giá trị thiếu sinh lý.**")
    
    st.write("**1. Kiểm tra dữ liệu trùng lặp**")
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        st.error(f"Phát hiện {duplicates} dòng trùng lặp")
        df = df.drop_duplicates().reset_index(drop=True)
    else:
        st.success("Không có dữ liệu trùng lặp ✅")
    
    st.write("**2. Xử lý giá trị 0 bất thường**")
    zero_sensitive = ['Insulin', 'SkinThickness']
    df_clean = df.copy()
    
    for col in zero_sensitive:
        zero_count = (df_clean[col] == 0).sum()
        if zero_count > 0:
            median_val = df_clean[df_clean[col] > 0][col].median()
            df_clean.loc[df_clean[col] == 0, col] = median_val
            st.success(f"Đã thay thế **{zero_count}** giá trị 0 trong **{col}** bằng median = **{median_val:.2f}**")
    
    os.makedirs('data', exist_ok=True)
    df_clean.to_csv(cleaned_file, index=False)
    st.success(f"✅ Đã lưu file dữ liệu đã tiền xử lý: **{cleaned_file}**")
    
    st.write("**3. Thống kê sau khi tiền xử lý**")
    stats = df_clean.describe().T[['mean', 'std', 'min', 'max']]
    stats['median'] = df_clean.median(numeric_only=True)
    st.dataframe(stats.round(2), use_container_width=True)
    
    st.download_button(
        label="📥 Tải dữ liệu đã làm sạch",
        data=df_clean.to_csv(index=False).encode('utf-8'),
        file_name='pima_diabetes_cleaned.csv',
        mime='text/csv'
    )

# Tải lại dữ liệu sạch cho các tab sau
if os.path.exists(cleaned_file):
    df = pd.read_csv(cleaned_file)

# ====================== TAB 4 ======================
with tab4:
    st.subheader("🔗 Ma trận tương quan & Phân tích đặc trưng")
    st.markdown("**Phân tích mối quan hệ giữa các biến và mức độ quan trọng của chúng đối với Outcome.**")
    
    st.write("**Ma trận tương quan giữa các biến**")
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax, fmt='.2f')
    st.pyplot(fig)
    st.markdown("**Nhận xét:** Glucose có tương quan mạnh nhất với Outcome (r ≈ 0.47).")

    st.subheader("Top đặc trưng tương quan với Outcome")
    corr_outcome = corr['Outcome'].sort_values(ascending=False)
    st.bar_chart(corr_outcome.drop('Outcome'))

    st.markdown("---")
    
    st.subheader("Phân tích Glucose với Outcome")
    col_g1, col_g2 = st.columns(2)
    
    with col_g1:
        st.write("**Hình 5.2a: Phân bố Glucose theo Outcome**")
        fig_box, ax1 = plt.subplots(figsize=(8, 6))
        sns.boxplot(x="Outcome", y="Glucose", data=df, palette="Set2", ax=ax1)
        ax1.set_title("Phân bố Glucose theo Outcome")
        st.pyplot(fig_box)
        st.caption("Glucose cao rõ rệt ở nhóm bị tiểu đường.")
    
    with col_g2:
        st.write("**Hình 5.2b: Đường cong ROC của Glucose**")
        fig_roc, ax2 = plt.subplots(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(df["Outcome"], df["Glucose"])
        roc_auc = auc(fpr, tpr)
        ax2.plot(fpr, tpr, color="darkorange", lw=2, label=f"Glucose (AUC = {roc_auc:.3f})")
        ax2.plot([0, 1], [0, 1], color="navy", linestyle="--")
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")
        ax2.set_title("Đường cong ROC của Glucose")
        ax2.legend(loc="lower right")
        st.pyplot(fig_roc)
        st.caption("Glucose là biến dự báo tốt với AUC khá cao.")

    st.markdown("---")

    st.subheader("Các cặp biến quan trọng")
    fig_pairs, axes = plt.subplots(1, 3, figsize=(18, 6))
    sns.regplot(x="BMI", y="SkinThickness", data=df, ax=axes[0], scatter_kws={'alpha':0.6})
    axes[0].set_title("BMI và Độ dày da")
    
    sns.regplot(x="Age", y="Pregnancies", data=df, color="g", ax=axes[1], scatter_kws={'alpha':0.6})
    axes[1].set_title("Tuổi và Số lần mang thai")
    
    sns.scatterplot(x="Glucose", y="Insulin", hue="Outcome", data=df, ax=axes[2], alpha=0.7)
    axes[2].set_title("Glucose và Insulin theo Outcome")
    
    plt.tight_layout()
    st.pyplot(fig_pairs)
    st.caption("Các biểu đồ cho thấy mối quan hệ tuyến tính và phân bố giữa các biến quan trọng.")

    st.markdown("---")

    st.subheader("Tầm quan trọng của các đặc trưng")
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    
    scores_mi = mutual_info_classif(X, y, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
    
    fig_imp, (ax_mi, ax_rf) = plt.subplots(1, 2, figsize=(15, 8))
    sns.barplot(x=scores_mi, y=X.columns, palette="viridis", ax=ax_mi)
    ax_mi.set_title("Điểm Thông tin Tương hỗ (Mutual Information)")
    
    sns.barplot(x=rf.feature_importances_, y=X.columns, palette="magma", ax=ax_rf)
    ax_rf.set_title("Tầm quan trọng từ Random Forest")
    plt.tight_layout()
    st.pyplot(fig_imp)

    st.subheader("Kiểm định Chi-square")
    chi2_scores, chi2_pvals = chi2(X, y)
    chi2_data = pd.DataFrame({
        "Biến số": X.columns,
        "Chi-square": chi2_scores,
        "p-value": chi2_pvals
    }).sort_values("Chi-square", ascending=False)
    
    st.dataframe(chi2_data.style.format({"Chi-square": "{:.2f}", "p-value": "{:.4f}"}), use_container_width=True)

    st.subheader("Hệ số Phóng đại Phương sai (VIF)")
    vif_data = pd.DataFrame()
    vif_data["Biến số"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]
    vif_data = vif_data.sort_values(by="VIF", ascending=False)
    st.dataframe(vif_data.style.format({"VIF": "{:.2f}"}), use_container_width=True)

# ====================== TAB 5 ======================
with tab5:
    st.subheader("📦 So sánh đặc trưng giữa người bị và không bị tiểu đường")
    st.markdown("**Boxplot giúp trực quan sự khác biệt rõ rệt giữa hai nhóm theo từng biến.**")
   
    # Boxplots gốc (giữ nguyên kích thước vì dùng Plotly)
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
    st.markdown("---")

    st.subheader("Phân bố chi tiết giữa nhóm khỏe mạnh và nhóm mắc bệnh")
    st.write("**Phân bố các biến số giữa hai nhóm bệnh nhân và khỏe mạnh**")
    
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
               'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
   
    fig, axes = plt.subplots(2, 4, figsize=(18, 11))
    axes = axes.flatten()
    for i, col in enumerate(columns):
        sns.kdeplot(data=df[df['Outcome'] == 0], x=col, ax=axes[i],
                    color='blue', fill=True, alpha=0.3, label='Không mắc')
        sns.kdeplot(data=df[df['Outcome'] == 1], x=col, ax=axes[i],
                    color='orange', fill=True, alpha=0.3, label='Mắc bệnh')
       
        mean_no = df[df['Outcome'] == 0][col].mean()
        mean_yes = df[df['Outcome'] == 1][col].mean()
        axes[i].axvline(mean_no, color='blue', linestyle='--', label=f'Mean Không mắc: {mean_no:.1f}')
        axes[i].axvline(mean_yes, color='orange', linestyle='--', label=f'Mean Mắc: {mean_yes:.1f}')
       
        axes[i].set_title(f'Phân bố {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Density')
        axes[i].legend()
    plt.tight_layout()
    plt.suptitle('Phân bố các biến số giữa hai nhóm bệnh nhân và khỏe mạnh', fontsize=16, y=1.02)
    st.pyplot(fig, use_container_width=True)
    st.caption("**Nhận xét:** Các biến Glucose, BMI, Age và Insulin có sự khác biệt rõ nét giữa hai nhóm.")
    st.markdown("---")

    # ==================== PHÂN TÍCH GLUCOSE & INSULIN ====================
    st.subheader("🔬 Phân tích Glucose và Insulin")
    
    st.markdown("**Phân bố bệnh theo nồng độ Glucose**")
    fig_glu = plt.figure(figsize=(7, 4))          # ← Giảm mạnh
    sns.histplot(data=df, x='Glucose', hue='Outcome', multiple='stack',
                 palette=['lightcoral', 'lightblue'], bins=30, kde=True)
    plt.title('Phân bố nồng độ Glucose', fontsize=13)
    plt.xlabel('Glucose (mg/dL)')
    plt.ylabel('Count')
    plt.legend(title='Outcome', labels=['Mắc bệnh (1)', 'Không mắc (0)'])
    plt.grid(axis='y', alpha=0.3)
    st.pyplot(fig_glu, use_container_width=True)
    st.caption("**Nhận xét:** Nhóm mắc bệnh có nồng độ Glucose cao hơn rõ rệt.")

    st.markdown("**Mối quan hệ Glucose - Insulin**")
    fig_gi = plt.figure(figsize=(7, 4.5))         # ← Giảm mạnh
    sns.scatterplot(x='Glucose', y='Insulin', data=df, hue='Outcome',
                    palette=['blue', 'orange'], alpha=0.7, s=50)
    plt.title('Mối quan hệ Glucose - Insulin', fontsize=13)
    plt.xlabel('Glucose (mg/dL)')
    plt.ylabel('Insulin (μU/mL)')
    plt.legend(title='Outcome', labels=['Không mắc (0)', 'Mắc bệnh (1)'])
    plt.grid(True, alpha=0.3)
    st.pyplot(fig_gi, use_container_width=True)
    st.caption("**Nhận xét:** Insulin thường cao hơn ở nhóm Glucose cao, đặc biệt ở người mắc bệnh.")
    st.markdown("---")

    # ==================== YẾU TỐ DI TRUYỀN ====================
    st.subheader("🧬 Phân tích theo yếu tố di truyền (Diabetes Pedigree Function)")
    
    st.markdown("**Phân bố Diabetes Pedigree Function**")
    fig_dpf1 = plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x='DiabetesPedigreeFunction', kde=True, color='green', bins=30)
    plt.title('Phân bố Diabetes Pedigree Function', fontsize=13)
    plt.xlabel('Diabetes Pedigree Function')
    plt.ylabel('Count')
    plt.grid(axis='y', alpha=0.3)
    st.pyplot(fig_dpf1, use_container_width=True)

    st.markdown("**Tác động của yếu tố di truyền tới nguy cơ bệnh**")
    fig_dpf2 = plt.figure(figsize=(7, 4))
    sns.boxplot(x='Outcome', y='DiabetesPedigreeFunction', data=df,
                palette=['lightgreen', 'salmon'])
    plt.title('Tác động của yếu tố di truyền tới nguy cơ bệnh', fontsize=13)
    plt.xlabel('Outcome')
    plt.ylabel('Diabetes Pedigree Function')
    plt.xticks([0, 1], ['Không mắc', 'Mắc bệnh'])
    plt.grid(axis='y', alpha=0.3)
    st.pyplot(fig_dpf2, use_container_width=True)

    st.markdown("**Di truyền kết hợp với Glucose**")
    fig_dpf3 = plt.figure(figsize=(7, 4.5))
    sns.scatterplot(x='DiabetesPedigreeFunction', y='Glucose', data=df, hue='Outcome',
                    palette=['blue', 'orange'], alpha=0.7, s=50)
    plt.title('Di truyền kết hợp với Glucose', fontsize=13)
    plt.xlabel('Diabetes Pedigree Function')
    plt.ylabel('Glucose (mg/dL)')
    plt.legend(title='Outcome', labels=['Không mắc (0)', 'Mắc bệnh (1)'])
    plt.grid(True, alpha=0.3)
    plt.axvline(0.6, color='green', linestyle='--', alpha=0.6, label='Ngưỡng di truyền cao (0.6)')
    plt.axhline(126, color='red', linestyle='--', alpha=0.6, label='Ngưỡng Glucose (126)')
    st.pyplot(fig_dpf3, use_container_width=True)
    st.markdown("---")

    # ==================== THEO SỐ LẦN MANG THAI ====================
    st.subheader("🤰 Phân tích theo số lần mang thai")
    
    st.markdown("**Số lần mang thai theo Outcome**")
    fig_preg1 = plt.figure(figsize=(7, 4))
    sns.boxplot(x='Outcome', y='Pregnancies', data=df,
                palette=['lightgreen', 'salmon'])
    plt.title('Số lần có thai theo Outcome', fontsize=13)
    plt.xlabel('Outcome')
    plt.ylabel('Pregnancies')
    plt.xticks([0, 1], ['Không mắc', 'Mắc bệnh'])
    plt.grid(axis='y', alpha=0.3)
    st.pyplot(fig_preg1, use_container_width=True)

    st.markdown("**Nguy cơ tiểu đường theo số lần mang thai**")
    preg_risk = df.groupby('Pregnancies')['Outcome'].mean().reset_index()
    preg_risk.columns = ['Pregnancies', 'Tỷ lệ mắc bệnh']
   
    fig_preg2 = plt.figure(figsize=(8, 4.5))
    sns.barplot(x='Pregnancies', y='Tỷ lệ mắc bệnh', data=preg_risk, color='purple', edgecolor='black')
    plt.title('Nguy cơ đái tháo đường theo số lần có thai', fontsize=13)
    plt.xlabel('Số lần có thai (Pregnancies)')
    plt.ylabel('Tỷ lệ mắc bệnh')
    plt.ylim(0, 1.1)
    plt.grid(axis='y', alpha=0.3)
    st.pyplot(fig_preg2, use_container_width=True)
    st.caption("**Nhận xét:** Nguy cơ mắc bệnh tăng rõ khi số lần mang thai ≥ 5.")
    
    st.success("✅ Tab 5 đã được thu nhỏ kích thước biểu đồ từ phần Glucose & Insulin trở đi!")

# ====================== TAB 6 ======================
with tab6:
    st.subheader("📈 Biểu đồ nâng cao & Phân cụm K-Means (K=4)")
    st.markdown("**Phân cụm giúp xác định các nhóm bệnh nhân có đặc điểm và nguy cơ khác nhau.**")
    
    X_cluster = df[["Glucose", "BMI", "Age"]]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)
    
    col_info1, col_info2 = st.columns(2)
    with col_info1:
        st.write("**Số lượng bệnh nhân theo cụm:**")
        st.bar_chart(df["Cluster"].value_counts().sort_index())
    with col_info2:
        cluster_rate = df.groupby("Cluster")["Outcome"].mean() * 100
        st.write("**Tỷ lệ mắc bệnh theo cụm (%):**")
        st.bar_chart(cluster_rate)
    
    st.markdown("---")
    
    c1, c2 = st.columns(2)
    with c1:
        st.write("**1. Phân cụm bệnh nhân theo Glucose và BMI**")
        fig1 = plt.figure(figsize=(9, 7))
        for cluster in range(4):
            subset = df[df["Cluster"] == cluster]
            plt.scatter(subset["Glucose"], subset["BMI"], label=f"Cụm {cluster}", alpha=0.7, s=60)
        plt.xlabel("Glucose")
        plt.ylabel("BMI")
        plt.title("Phân cụm bệnh nhân (K=4) theo Glucose và BMI")
        plt.legend()
        st.pyplot(fig1)
    
    with c2:
        st.write("**2. Phân bố cụm theo Tuổi và Glucose**")
        fig2 = plt.figure(figsize=(9, 7))
        for cluster in range(4):
            subset = df[df["Cluster"] == cluster]
            plt.scatter(subset["Age"], subset["Glucose"], label=f"Cụm {cluster}", alpha=0.7, s=60)
        plt.xlabel("Tuổi")
        plt.ylabel("Glucose")
        plt.title("Phân bố cụm theo Tuổi và Glucose")
        plt.legend()
        st.pyplot(fig2)
    
    c3, c4 = st.columns(2)
    with c3:
        st.write("**3. Phân bố cụm theo BMI và Glucose**")
        fig3 = plt.figure(figsize=(9, 7))
        for cluster in range(4):
            subset = df[df["Cluster"] == cluster]
            plt.scatter(subset["BMI"], subset["Glucose"], label=f"Cụm {cluster}", alpha=0.7, s=60)
        plt.xlabel("BMI")
        plt.ylabel("Glucose")
        plt.title("Phân bố cụm theo BMI và Glucose")
        plt.legend()
        st.pyplot(fig3)
    
    with c4:
        st.write("**4. Tỷ lệ mắc bệnh theo từng cụm**")
        fig4 = plt.figure(figsize=(9, 7))
        cluster_rate = df.groupby("Cluster")["Outcome"].mean() * 100
        bars = cluster_rate.plot(kind="bar", color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        plt.ylabel("Tỷ lệ mắc bệnh (%)")
        plt.title("Tỷ lệ mắc bệnh theo từng cụm")
        plt.xticks(rotation=0)
        for i, v in enumerate(cluster_rate):
            plt.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=11)
        st.pyplot(fig4)
    
    st.write("**5. Phân bố số lượng bệnh nhân theo cụm**")
    fig5 = plt.figure(figsize=(8, 8))
    cluster_counts = df["Cluster"].value_counts().sort_index()
    plt.pie(cluster_counts, labels=[f"Cụm {i}" for i in cluster_counts.index],
            autopct="%1.1f%%", startangle=90, colors=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    plt.title("Phân bố số lượng bệnh nhân theo cụm")
    st.pyplot(fig5)
    
    st.markdown("---")
    st.info("**Nhận xét chính:** Cụm có Glucose và BMI cao thường có tỷ lệ mắc bệnh cao hơn đáng kể. Phân cụm hỗ trợ tốt cho việc phân tầng nguy cơ.")

st.success("✅ Hoàn thành phân tích!")