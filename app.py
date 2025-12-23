import streamlit as st
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Muat model yang sudah disimpan
gnb = joblib.load('naive_bayes_model.pkl')

# Muat parameter scaling yang telah disimpan
scaling_params = joblib.load('scaling_params.pkl')

# Streamlit interface
st.title('Prediksi Pembelian Produk')
st.sidebar.header('Input Data Pengguna')

# Form input untuk data pengguna
gender = st.sidebar.selectbox('Pilih Gender', ['Female', 'Male'])
age = st.sidebar.slider('Usia Pengguna', 18, 100, 30)
salary = st.sidebar.slider('Gaji Pengguna (per tahun)', 0, 200000, 50000)

# Encoding Gender
gender_encoded = 1 if gender == 'Male' else 0

# Lakukan preprocessing input pengguna agar sesuai dengan data training
# Scaling sesuai dengan data yang sudah ada pada dataset training
age_scaled = (age - scaling_params['mean_age']) / scaling_params['std_age']
salary_scaled = (salary - scaling_params['mean_salary']) / scaling_params['std_salary']

# Membuat prediksi untuk input pengguna
input_data = pd.DataFrame({
    'Gender': [gender_encoded],
    'Age': [age_scaled],
    'EstimatedSalary': [salary_scaled]
})

# Prediksi kelas dan probabilitas
probabilities = gnb.predict_proba(input_data)

# Menggunakan threshold untuk memutuskan apakah pembelian atau tidak
threshold = 0.5  # Threshold untuk memutuskan prediksi
prediction = 1 if probabilities[0][1] >= threshold else 0

prob_purchase = probabilities[0][1] * 100  # Probabilitas Pembelian
prob_no_purchase = probabilities[0][0] * 100  # Probabilitas Tidak Pembelian

# Menampilkan hasil prediksi
if prediction == 1:
    st.write("Prediksi: Pembelian Produk (Ya)")
else:
    st.write("Prediksi: Tidak Pembelian Produk (Tidak)")

# Menampilkan probabilitas
st.write("Probabilitas:")
st.write(f"Peluang Pembelian: {prob_purchase:.2f}%")
st.write(f"Peluang Tidak Pembelian: {prob_no_purchase:.2f}%")
