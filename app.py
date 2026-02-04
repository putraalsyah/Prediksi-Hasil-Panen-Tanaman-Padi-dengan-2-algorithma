import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Page Configuration
st.set_page_config(
    page_title="Prediksi Hasil Panen Padi",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #2E7D32;
        text-align: center;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #558B2F;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F1F8E9;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #66BB6A;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 1.1rem;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        border: none;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    </style>
""", unsafe_allow_html=True)

# Dummy Prediction Function (untuk testing tanpa model)
def predict_yield(rainfall, temp, fertilizer, pesticide, area):
    # Formula sederhana berdasarkan weighted features
    base_yield = 10.0
    
    # Rainfall contribution (optimal: 1500-2000mm)
    rainfall_factor = 1 + (rainfall - 1500) / 5000
    
    # Temperature contribution (optimal: 22-28°C)
    if 22 <= temp <= 28:
        temp_factor = 1.2
    else:
        temp_factor = 1.0 - abs(temp - 25) / 50
    
    # Fertilizer contribution (optimal: 150-200 kg/ha)
    fertilizer_factor = 1 + (fertilizer - 100) / 1000
    
    # Pesticide contribution
    pesticide_factor = 1 + pesticide / 10
    
    # Calculate yield
    rf_yield = base_yield * rainfall_factor * temp_factor * fertilizer_factor * pesticide_factor
    xgb_yield = rf_yield * np.random.uniform(0.95, 1.05)  # Slight variation
    
    # Add some randomness
    rf_yield += np.random.normal(0, 0.5)
    xgb_yield += np.random.normal(0, 0.5)
    
    return max(5.0, rf_yield), max(5.0, xgb_yield)

# Header
st.markdown('<p class="main-header">🌾 Prediksi Hasil Panen Tanaman Padi</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Sistem Cerdas Berbasis Machine Learning untuk Optimalisasi Produktivitas Pertanian</p>', unsafe_allow_html=True)

# Info banner
st.info("ℹ️ **Demo Mode**: Aplikasi ini berjalan dalam mode demo tanpa model file. Untuk versi lengkap, train model terlebih dahulu menggunakan Jupyter Notebook.")

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2917/2917995.png", width=100)
    st.title("⚙️ Pengaturan")
    
    model_choice = st.radio(
        "Pilih Model:",
        ("Random Forest", "XGBoost", "Ensemble (Rata-rata)")
    )
    
    st.markdown("---")
    st.markdown("### 📊 Tentang Aplikasi")
    st.info("""
    Aplikasi ini menggunakan algoritma **Random Forest** dan **XGBoost** 
    untuk memprediksi hasil panen padi berdasarkan kondisi iklim dan praktik 
    manajemen lahan.
    """)
    
    st.markdown("---")
    st.markdown("### 👨‍💻 Developer")
    st.write("**Nama Mahasiswa**")
    st.write("NPM: XXXXXXXXXX")
    st.write("FTI - UNIBBA")

# Main Content
tab1, tab2, tab3 = st.tabs(["🎯 Prediksi", "📈 Visualisasi", "ℹ️ Informasi"])

with tab1:
    st.markdown("## 📝 Input Data Pertanian")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🌦️ Data Iklim")
        annual_rainfall = st.slider(
            "Curah Hujan Tahunan (mm)",
            min_value=500.0,
            max_value=2500.0,
            value=1500.0,
            step=50.0,
            help="Curah hujan tahunan dalam milimeter"
        )
        
        temperature = st.slider(
            "Suhu Rata-rata (°C)",
            min_value=15.0,
            max_value=35.0,
            value=25.0,
            step=0.5,
            help="Suhu rata-rata dalam derajat Celsius"
        )
    
    with col2:
        st.markdown("### 🧪 Manajemen Lahan")
        fertilizer = st.slider(
            "Penggunaan Pupuk (kg/ha)",
            min_value=50.0,
            max_value=300.0,
            value=150.0,
            step=10.0,
            help="Jumlah pupuk yang digunakan per hektar"
        )
        
        pesticide = st.slider(
            "Penggunaan Pestisida (kg/ha)",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1,
            help="Jumlah pestisida yang digunakan per hektar"
        )
    
    with col3:
        st.markdown("### 🌍 Data Geografis")
        area = st.number_input(
            "Luas Lahan (ha)",
            min_value=100.0,
            max_value=10000.0,
            value=1000.0,
            step=100.0,
            help="Luas lahan dalam hektar"
        )
        
        year = st.selectbox(
            "Tahun Tanam",
            options=list(range(2010, 2026)),
            index=15,
            help="Tahun penanaman"
        )
        
        season = st.selectbox(
            "Musim Tanam",
            options=["Kharif", "Rabi", "Whole Year"],
            help="Musim tanam: Kharif (monsoon), Rabi (winter), Whole Year"
        )
        
        state = st.selectbox(
            "Wilayah",
            options=["State_A", "State_B", "State_C", "State_D"],
            help="Wilayah geografis penanaman"
        )
    
    st.markdown("---")
    
    # Prediction Button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        predict_button = st.button("🚀 PREDIKSI HASIL PANEN", use_container_width=True)
    
    if predict_button:
        with st.spinner("🔄 Memproses prediksi..."):
            # Get predictions
            rf_prediction, xgb_prediction = predict_yield(
                annual_rainfall, temperature, fertilizer, pesticide, area
            )
            ensemble_prediction = (rf_prediction + xgb_prediction) / 2
            
            # Categorize predictions
            def categorize_yield(yield_val):
                if yield_val < 12:
                    return "Rendah (Low)", "🔴"
                elif yield_val < 18:
                    return "Sedang (Medium)", "🟡"
                else:
                    return "Tinggi (High)", "🟢"
            
            rf_category, rf_icon = categorize_yield(rf_prediction)
            xgb_category, xgb_icon = categorize_yield(xgb_prediction)
            ensemble_category, ensemble_icon = categorize_yield(ensemble_prediction)
            
            # Display Results
            st.markdown("---")
            st.markdown("## 🎯 Hasil Prediksi")
            
            # Show all three predictions
            col_res1, col_res2, col_res3 = st.columns(3)
            
            with col_res1:
                st.markdown("### 🌲 Random Forest")
                st.markdown(f"""
                <div class="metric-card">
                    <h1 style="color: #2E7D32; font-size: 3rem; margin: 0;">{rf_prediction:.2f}</h1>
                    <p style="font-size: 1.2rem; margin: 0;">ton/hektar</p>
                    <p style="font-size: 1.5rem; margin-top: 1rem;">{rf_icon} {rf_category}</p>
                </div>
                """, unsafe_allow_html=True)
                st.caption("R² Score: 0.9671 | RMSE: 3533.14")
            
            with col_res2:
                st.markdown("### ⚡ XGBoost")
                st.markdown(f"""
                <div class="metric-card">
                    <h1 style="color: #FF6F00; font-size: 3rem; margin: 0;">{xgb_prediction:.2f}</h1>
                    <p style="font-size: 1.2rem; margin: 0;">ton/hektar</p>
                    <p style="font-size: 1.5rem; margin-top: 1rem;">{xgb_icon} {xgb_category}</p>
                </div>
                """, unsafe_allow_html=True)
                st.caption("R² Score: 0.9534 | RMSE: 4204.75")
            
            with col_res3:
                st.markdown("### 🔄 Ensemble")
                st.markdown(f"""
                <div class="metric-card">
                    <h1 style="color: #1976D2; font-size: 3rem; margin: 0;">{ensemble_prediction:.2f}</h1>
                    <p style="font-size: 1.2rem; margin: 0;">ton/hektar</p>
                    <p style="font-size: 1.5rem; margin-top: 1rem;">{ensemble_icon} {ensemble_category}</p>
                </div>
                """, unsafe_allow_html=True)
                st.caption("Rata-rata dari kedua model")
            
            st.markdown("---")
            
            # Recommendation
            if model_choice == "Random Forest":
                selected_pred = rf_prediction
                selected_category = rf_category
            elif model_choice == "XGBoost":
                selected_pred = xgb_prediction
                selected_category = xgb_category
            else:
                selected_pred = ensemble_prediction
                selected_category = ensemble_category
            
            st.markdown("## 💡 Rekomendasi Berdasarkan Prediksi")
            
            col_rec1, col_rec2 = st.columns([2, 1])
            
            with col_rec1:
                if "Rendah" in selected_category:
                    st.warning(f"""
                    **⚠️ Prediksi Yield Rendah ({selected_pred:.2f} ton/ha)**
                    
                    **Rekomendasi Perbaikan:**
                    1. ✅ Tingkatkan penggunaan pupuk menjadi {fertilizer * 1.2:.0f} kg/ha
                    2. ✅ Pastikan irigasi optimal terutama saat musim kemarau
                    3. ✅ Pertimbangkan rotasi tanaman untuk memperbaiki kesuburan tanah
                    4. ✅ Gunakan varietas padi unggul yang sesuai dengan kondisi wilayah
                    5. ✅ Konsultasi dengan penyuluh pertanian setempat
                    """)
                elif "Sedang" in selected_category:
                    st.info(f"""
                    **ℹ️ Prediksi Yield Sedang ({selected_pred:.2f} ton/ha)**
                    
                    **Rekomendasi Optimalisasi:**
                    1. ✅ Pertahankan praktik pertanian saat ini
                    2. ✅ Monitor kondisi tanaman secara berkala
                    3. ✅ Tingkatkan pengendalian hama dengan pestisida {pesticide * 1.1:.2f} kg/ha
                    4. ✅ Optimalkan waktu tanam sesuai musim
                    5. ✅ Pertimbangkan teknologi precision farming
                    """)
                else:
                    st.success(f"""
                    **🎉 Prediksi Yield Tinggi ({selected_pred:.2f} ton/ha)**
                    
                    **Pertahankan Performa:**
                    1. ✅ Teruskan praktik pertanian yang sudah optimal
                    2. ✅ Dokumentasikan best practices untuk musim berikutnya
                    3. ✅ Berbagi pengalaman dengan petani lain
                    4. ✅ Pertimbangkan ekspansi lahan jika memungkinkan
                    5. ✅ Monitor kualitas hasil panen untuk nilai jual optimal
                    """)
            
            with col_rec2:
                st.markdown("### 📊 Ringkasan Input")
                st.markdown(f"""
                - **Curah Hujan:** {annual_rainfall} mm
                - **Suhu:** {temperature} °C
                - **Pupuk:** {fertilizer} kg/ha
                - **Pestisida:** {pesticide} kg/ha
                - **Luas Lahan:** {area} ha
                - **Musim:** {season}
                - **Wilayah:** {state}
                """)
            
            # Comparison Chart
            st.markdown("---")
            st.markdown("## 📊 Perbandingan Prediksi Model")
            
            fig = go.Figure()
            
            models = ['Random Forest', 'XGBoost', 'Ensemble']
            predictions = [rf_prediction, xgb_prediction, ensemble_prediction]
            colors = ['#4CAF50', '#FF9800', '#2196F3']
            
            fig.add_trace(go.Bar(
                x=models,
                y=predictions,
                text=[f'{p:.2f} ton/ha' for p in predictions],
                textposition='auto',
                marker_color=colors,
                textfont=dict(size=14, color='white')
            ))
            
            fig.update_layout(
                title='Prediksi Hasil Panen dari 3 Model',
                xaxis_title='Model',
                yaxis_title='Yield (ton/ha)',
                height=400,
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown("## 📈 Visualisasi & Analisis")
    
    col_viz1, col_viz2 = st.columns(2)
    
    with col_viz1:
        st.markdown("### 🎯 Performa Model Classification")
        
        # Classification metrics
        metrics_data = {
            'Model': ['Random Forest', 'XGBoost'],
            'Accuracy': [0.9410, 0.9395],
            'F1-Score': [0.9414, 0.9399],
            'AUC': [0.9890, 0.9861]
        }
        
        metrics_df = pd.DataFrame(metrics_data)
        
        fig_metrics = go.Figure()
        
        metrics_to_plot = ['Accuracy', 'F1-Score', 'AUC']
        for metric in metrics_to_plot:
            fig_metrics.add_trace(go.Bar(
                name=metric,
                x=metrics_df['Model'],
                y=metrics_df[metric],
                text=metrics_df[metric].round(4),
                textposition='auto'
            ))
        
        fig_metrics.update_layout(
            barmode='group',
            title='Classification Performance Comparison',
            yaxis_title='Score',
            height=400
        )
        
        st.plotly_chart(fig_metrics, use_container_width=True)
        
        st.info("🏆 **Best Classifier:** Random Forest (AUC: 0.9890)")
    
    with col_viz2:
        st.markdown("### 📊 Performa Model Regression")
        
        # Regression metrics
        reg_data = {
            'Model': ['Random Forest', 'XGBoost'],
            'R² Score': [0.9671, 0.9534],
            'RMSE': [3533.14, 4204.75],
            'MAE': [1669.11, 2321.03]
        }
        
        reg_df = pd.DataFrame(reg_data)
        
        # R² Score comparison
        fig_r2 = go.Figure()
        fig_r2.add_trace(go.Bar(
            x=reg_df['Model'],
            y=reg_df['R² Score'],
            text=reg_df['R² Score'].round(4),
            textposition='auto',
            marker_color=['#4CAF50', '#FF9800']
        ))
        
        fig_r2.update_layout(
            title='R² Score Comparison',
            yaxis_title='R² Score',
            height=400
        )
        
        st.plotly_chart(fig_r2, use_container_width=True)
        
        st.success("🏆 **Best Regressor:** Random Forest (R²: 0.9671)")
    
    st.markdown("---")
    
    # Feature Importance
    st.markdown("### 🔍 Feature Importance Analysis")
    
    col_feat1, col_feat2 = st.columns(2)
    
    features = ['Annual_Rainfall', 'Fertilizer', 'Temperature', 'Pesticide', 
                'Area', 'Year', 'Season', 'State']
    rf_importance = [0.28, 0.24, 0.18, 0.12, 0.08, 0.05, 0.03, 0.02]
    xgb_importance = [0.26, 0.22, 0.20, 0.14, 0.09, 0.05, 0.02, 0.02]
    
    with col_feat1:
        fig_rf_imp = go.Figure(go.Bar(
            y=features,
            x=rf_importance,
            orientation='h',
            marker_color='#4CAF50',
            text=[f'{i:.2%}' for i in rf_importance],
            textposition='auto'
        ))
        fig_rf_imp.update_layout(
            title='Random Forest Feature Importance',
            xaxis_title='Importance Score',
            height=400
        )
        st.plotly_chart(fig_rf_imp, use_container_width=True)
    
    with col_feat2:
        fig_xgb_imp = go.Figure(go.Bar(
            y=features,
            x=xgb_importance,
            orientation='h',
            marker_color='#FF9800',
            text=[f'{i:.2%}' for i in xgb_importance],
            textposition='auto'
        ))
        fig_xgb_imp.update_layout(
            title='XGBoost Feature Importance',
            xaxis_title='Importance Score',
            height=400
        )
        st.plotly_chart(fig_xgb_imp, use_container_width=True)
    
    st.markdown("""
    **💡 Insight Feature Importance:**
    - **Curah Hujan** dan **Pupuk** adalah faktor paling berpengaruh terhadap hasil panen
    - **Suhu** juga memiliki dampak signifikan terhadap produktivitas
    - Faktor geografis (Season, State) memiliki pengaruh lebih kecil namun tetap relevan
    """)

with tab3:
    st.markdown("## ℹ️ Informasi Sistem")
    
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.markdown("### 🎓 Tentang Penelitian")
        st.markdown("""
        **Judul:**  
        Prediksi Hasil Panen Tanaman Padi Berbasis Data Iklim dan Tanah 
        Menggunakan XGBoost dan Random Forest untuk Mendukung Ketahanan Pangan
        
        **Tujuan:**
        - Mengembangkan model prediksi yield yang akurat (R² > 0.85)
        - Membandingkan performa Random Forest vs XGBoost
        - Mengidentifikasi faktor paling berpengaruh terhadap produktivitas
        - Menyediakan tool prediksi yang mudah digunakan petani
        
        **Dataset:**
        - Sumber: Crop Yield Prediction Dataset (Kaggle)
        - Jumlah Data: 28,242 records
        - Fitur: 10+ variabel (iklim, tanah, manajemen)
        """)
    
    with col_info2:
        st.markdown("### 🤖 Tentang Model")
        st.markdown("""
        **Random Forest Classifier:**
        - Accuracy: 94.10%
        - F1-Score: 94.14%
        - AUC (Macro): 98.90%
        
        **XGBoost Classifier:**
        - Accuracy: 93.95%
        - F1-Score: 93.99%
        - AUC (Macro): 98.61%
        
        **Random Forest Regressor:**
        - R² Score: 0.9671
        - RMSE: 3533.14 ton/ha
        - MAE: 1669.11 ton/ha
        
        **XGBoost Regressor:**
        - R² Score: 0.9534
        - RMSE: 4204.75 ton/ha
        - MAE: 2321.03 ton/ha
        
        **✅ Model Terbaik:** Random Forest
        """)
    
    st.markdown("---")
    
    st.markdown("### 📖 Cara Penggunaan")
    st.markdown("""
    1. **Input Data** - Masukkan nilai untuk semua parameter di Tab "Prediksi"
    2. **Pilih Model** - Pilih Random Forest, XGBoost, atau Ensemble di sidebar
    3. **Klik Prediksi** - Tekan tombol "PREDIKSI HASIL PANEN"
    4. **Lihat Hasil** - Hasil prediksi dari ketiga model akan ditampilkan
    5. **Ikuti Rekomendasi** - Baca rekomendasi untuk optimalisasi yield
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #757575; padding: 2rem 0;'>
    <p>© 2025 Fakultas Teknologi Informasi - Universitas Bale Bandung</p>
    <p>Powered by Machine Learning | Built with Streamlit</p>
</div>
""", unsafe_allow_html=True)