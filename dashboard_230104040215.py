# =====================================================
# UTS BIG DATA - SMART HOSPITAL DASHBOARD
# NIM: 230104040215 - Helma Afifah
# =====================================================

import streamlit as st
from pyspark.sql import SparkSession
import plotly.express as px
import pandas as pd
from sklearn.linear_model import LinearRegression
import os

# Absolute Path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

st.set_page_config(page_title="Smart Hospital Dashboard", layout="wide")
st.title("🏥 Smart Hospital Monitoring System")
st.caption("NIM: 230104040215 - Helma Afifah | UIN Antasari 2026")

# =============================
# INIT SPARK
# =============================
@st.cache_resource
def get_spark():
    return SparkSession.builder.appName("Hospital_Dashboard").getOrCreate()

spark = get_spark()

# =============================
# LOAD DATA
# =============================
def load_parquet(folder_name):
    path = os.path.join(OUTPUT_DIR, folder_name)
    if not os.path.exists(path):
        st.error(f"Folder '{folder_name}' tidak ditemukan! Jalankan main script dulu.")
        st.stop()
    return spark.read.parquet(path).toPandas()

try:
    pdf = load_parquet("patient_total")
    pdf_time = load_parquet("patient_time")
    pdf_ml = load_parquet("ml_data")
except Exception as e:
    st.error(f"Gagal memuat data: {e}")
    st.stop()

# =============================
# SIDEBAR FILTER
# =============================
st.sidebar.header("🔍 Filter")
rooms = pdf["room"].unique().tolist()
selected_room = st.sidebar.selectbox("Pilih Ruangan", rooms)
filtered_pdf = pdf[pdf["room"] == selected_room]

# =============================
# KPI METRICS
# =============================
st.subheader("📊 Key Performance Indicators")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Pasien (Semua Ruangan)", int(pdf["total_patient"].sum()))
with col2:
    st.metric(f"Total Pasien - {selected_room}", int(filtered_pdf["total_patient"].sum()))
with col3:
    peak_room = pdf.loc[pdf["total_patient"].idxmax(), "room"]
    st.metric("Ruangan Tersibuk", peak_room)

st.markdown("---")

# =============================
# VISUALISASI
# =============================
c1, c2 = st.columns(2)

with c1:
    st.subheader("📈 Tren Pasien per 15 Menit")
    pdf_time["start_time"] = pdf_time["window"].apply(
        lambda x: x[0] if isinstance(x, tuple) else x.start)
    fig_line = px.line(pdf_time, x="start_time", y="total_patient",
                       color="room", title="Tren Pasien per Ruangan")
    st.plotly_chart(fig_line, use_container_width=True)

with c2:
    st.subheader("📊 Total Pasien per Ruangan")
    fig_bar = px.bar(pdf, x="room", y="total_patient",
                     color="room", title="Total Pasien per Ruangan")
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# =============================
# AI PREDICTION
# =============================
st.subheader("🤖 Prediksi Jumlah Pasien (Linear Regression)")

X = pdf_ml[["hour"]]
y = pdf_ml["patient_count"]
model = LinearRegression()
model.fit(X, y)

hour_input = st.slider("Pilih Jam Prediksi", 0, 23, 9)
pred = model.predict([[hour_input]])
st.success(f"Prediksi jumlah pasien pada jam {hour_input}:00 adalah **{int(pred[0])} pasien**")

st.markdown("---")

# =============================
# ANALISIS JAM TERSIBUK
# =============================
st.subheader("🔍 Analisis Jam Pasien Tertinggi")
hourly = pdf_ml.groupby("hour")["patient_count"].mean().reset_index()
peak_hour = hourly.loc[hourly["patient_count"].idxmax(), "hour"]
fig_hour = px.line(hourly, x="hour", y="patient_count",
                   title="Rata-rata Pasien per Jam")
st.plotly_chart(fig_hour, use_container_width=True)
st.info(f"Jam tersibuk: {peak_hour}:00 dengan rata-rata {int(hourly['patient_count'].max())} pasien")
