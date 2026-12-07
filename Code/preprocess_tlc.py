import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, hour, dayofweek, when

# 1. Initialize Spark Session with 32GB Executor RAM
spark = SparkSession.builder \
    .appName("TLC_Preprocess_Pipeline") \
    .master("local[4]") \
    .config("spark.executor.memory", "32g") \
    .config("spark.driver.memory", "16g") \
    .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("[+] Loading raw Parquet data...")
data_path = os.path.expanduser("~/tlc_data")
raw_df = spark.read.parquet(data_path)

# 2. Distributed Cleaning: Filter corrupted and negative values
print("[+] Filtering outliers and invalid records...")
cleaned_df = raw_df.filter(
    (col("trip_miles") > 0.1) & (col("trip_miles") < 150) &
    (col("trip_time") > 60) & (col("trip_time") < 14400) &
    (col("base_passenger_fare") > 2.50) &
    (col("PULocationID").isNotNull()) &
    (col("DOLocationID").isNotNull())
)

# 3. Feature Engineering: Extract temporal attributes and binary flags
print("[+] Engineering temporal features and binary flags...")
featured_df = cleaned_df.withColumn("pickup_hour", hour(col("pickup_datetime"))) \
    .withColumn("pickup_day", dayofweek(col("pickup_datetime"))) \
    .withColumn("is_shared", when(col("shared_request_flag") == "Y", 1).otherwise(0)) \
    .withColumn("is_wav", when(col("wav_request_flag") == "Y", 1).otherwise(0)) \
    .withColumn("is_tipped", when(col("tips") > 0.0, 1).otherwise(0))

# 4. Select the final tabular feature matrix
selected_features = [
    "PULocationID", "DOLocationID", "trip_miles", "trip_time",
    "base_passenger_fare", "driver_pay", "congestion_surcharge",
    "pickup_hour", "pickup_day", "is_shared", "is_wav", "is_tipped"
]
ml_df = featured_df.select(selected_features)

# 5. Check class balance and total cleaned rows
start_time = time.time()
print("\n[+] Calculating class balance across partitions...")
class_balance = ml_df.groupBy("is_tipped").count().collect()

total_valid_rows = sum([row["count"] for row in class_balance])
duration = round(time.time() - start_time, 2)

print("\n" + "="*50)
print(f"Total Usable Rows: {total_valid_rows:,}")
for row in class_balance:
    label_name = "Tipped (1)" if row["is_tipped"] == 1 else "No Tip (0)"
    pct = round((row["count"] / total_valid_rows) * 100, 2)
    print(f"  {label_name}: {row['count']:,} ({pct}%)")
print(f"Aggregation completed in: {duration} seconds")
print("="*50 + "\n")

spark.stop()