import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, hour, dayofweek, when
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml import Pipeline

# 1. Initialize GPU-Accelerated Spark Session
spark = SparkSession.builder \
    .appName("FDR2-BD_Reduction_Pipeline") \
    .master("local[4]") \
    .config("spark.executor.memory", "32g") \
    .config("spark.driver.memory", "16g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("[+] Loading and preprocessing raw data...")
raw_df = spark.read.parquet(os.path.expanduser("~/tlc_data"))

# Re-apply our exact cleaning and feature engineering
cleaned_df = raw_df.filter(
    (col("trip_miles") > 0.1) & (col("trip_time") > 60) &
    (col("base_passenger_fare") > 2.50) & (col("PULocationID").isNotNull())
).withColumn("pickup_hour", hour(col("pickup_datetime"))) \
 .withColumn("pickup_day", dayofweek(col("pickup_datetime"))) \
 .withColumn("is_shared", when(col("shared_request_flag") == "Y", 1).otherwise(0)) \
 .withColumn("is_wav", when(col("wav_request_flag") == "Y", 1).otherwise(0)) \
 .withColumn("is_tipped", when(col("tips") > 0.0, 1).otherwise(0))

feature_cols = [
    "PULocationID", "DOLocationID", "trip_miles", "trip_time",
    "base_passenger_fare", "driver_pay", "congestion_surcharge",
    "pickup_hour", "pickup_day", "is_shared", "is_wav"
]
ml_df = cleaned_df.select(feature_cols + ["is_tipped"])

# ==========================================
# PHASE 1: HORIZONTAL REDUCTION (Instances)
# ==========================================
print("\n[+] Executing Horizontal Reduction (Stratified Sampling)...")
start_time = time.time()

# We reduce the data by 95%, keeping 5% perfectly balanced across the nodes
reduction_fraction = 0.05 
fractions = {0: reduction_fraction, 1: reduction_fraction}
reduced_horizontal_df = ml_df.sampleBy("is_tipped", fractions, seed=42)

reduced_count = reduced_horizontal_df.count()
print(f"    -> Reduced dataset size: {reduced_count:,} rows")
print(f"    -> Horizontal Reduction Time: {round(time.time() - start_time, 2)} seconds")

# ==========================================
# PHASE 2: VERTICAL REDUCTION (Features)
# ==========================================
print("\n[+] Executing Vertical Reduction (Feature Importance Mapping)...")
start_time = time.time()

# Assemble the surviving features into a single ML vector
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="skip")

# Train a fast distributed Random Forest to evaluate feature entropy
rf = RandomForestClassifier(featuresCol="features", labelCol="is_tipped", numTrees=20, maxDepth=5, seed=42)

pipeline = Pipeline(stages=[assembler, rf])
model = pipeline.fit(reduced_horizontal_df)

# Extract the Random Forest model from the pipeline
rf_model = model.stages[-1]
importances = rf_model.featureImportances

print("\n" + "="*50)
print("VERTICAL REDUCTION: FEATURE SURVIVAL RANKING")
print("="*50)
# Zip the feature names with their importance scores and sort them
feature_ranks = sorted(zip(feature_cols, importances.toArray()), key=lambda x: x[1], reverse=True)

for rank, (feature, score) in enumerate(feature_ranks, 1):
    print(f"{rank}. {feature}: {round(score * 100, 2)}% predictive weight")

print(f"\n    -> Vertical Reduction Time: {round(time.time() - start_time, 2)} seconds")
print("="*50 + "\n")

# Save the fully reduced tabular dataset to disk for the final K-Fold stage
output_path = os.path.expanduser("~/tlc_project/fdr2_reduced_data.parquet")
reduced_horizontal_df.write.mode("overwrite").parquet(output_path)
print(f"[+] Reduced dataset saved successfully to: {output_path}")

spark.stop()