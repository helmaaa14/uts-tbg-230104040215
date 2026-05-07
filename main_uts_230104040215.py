# =====================================================
# UTS BIG DATA - SMART HOSPITAL MONITORING SYSTEM
# NIM: 230104040215 - Helma Afifah
# =====================================================

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window, sum as _sum, hour
import random
from datetime import datetime, timedelta
import os
import shutil

# Absolute Path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# =============================
# INIT SPARK
# =============================
spark = SparkSession.builder \
    .appName("UTS_Hospital_Monitoring") \
    .config("spark.sql.parquet.compression.codec", "snappy") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

print("🚀 Spark Ready - Smart Hospital Monitoring System")

# =============================
# PREPARE OUTPUT FOLDER
# =============================
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================
# GENERATE DUMMY DATA
# =============================
rooms = ["ICU", "Emergency", "Pharmacy"]
start_time = datetime(2026, 5, 7, 7, 0)

sensor_data = []
for i in range(120):
    for room in rooms:
        sensor_data.append((
            start_time + timedelta(minutes=i),
            room,
            random.randint(5, 80)
        ))

sensor_df = spark.createDataFrame(sensor_data, ["timestamp", "room", "patient_count"])
print(f"✅ Data generated: {sensor_df.count()} records")

# =============================
# SPARK TRANSFORMATION
# =============================
# 1. Total pasien per ruangan
patient_total_df = sensor_df.groupBy("room") \
    .agg(_sum("patient_count").alias("total_patient"))

# 2. Tren pasien per 15 menit
patient_time_df = sensor_df.groupBy(
    window(col("timestamp"), "15 minutes"),
    "room"
).agg(_sum("patient_count").alias("total_patient"))

# 3. Dataset AI berbasis jam
ml_df = sensor_df.withColumn("hour", hour(col("timestamp")))

# =============================
# SAVE TO PARQUET
# =============================
def save_data(df, folder_name):
    path = os.path.join(OUTPUT_DIR, folder_name)
    print(f"💾 Menyimpan data ke: {path}...")
    df.write.mode("overwrite").parquet(path)

try:
    save_data(patient_total_df, "patient_total")
    save_data(patient_time_df, "patient_time")
    save_data(ml_df, "ml_data")
    print("\n✅ SEMUA DATA BERHASIL DISIMPAN KE FOLDER OUTPUT")
except Exception as e:
    print(f"\n❌ ERROR: {str(e)}")

spark.stop()
print("🔒 Spark Session Closed. Silakan jalankan Dashboard sekarang.")
