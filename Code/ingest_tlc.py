import os
from pyspark.sql import SparkSession
import time

# 1. Initialize Spark in Standalone Mode with GPU Allocation
spark = SparkSession.builder \
    .appName("NYC_TLC_GPU_Ingestion") \
    .master("local[4]") \
    .config("spark.driver.resource.gpu.amount", "0") \
    .config("spark.executor.resource.gpu.amount", "2") \
    .config("spark.executor.resource.gpu.discoveryScript", os.path.expanduser("~/spark_gpu/getGpusResources.sh")) \
    .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
    .config("spark.executor.memory", "32g") \
    .config("spark.driver.memory", "16g") \
    .getOrCreate()

print("\n[+] Spark Cluster Initialized with GPU Resources.")

# 2. Load the Parquet Data
data_path = os.path.expanduser("~/tlc_data")
print(f"[+] Loading Parquet files from: {data_path}")

start_time = time.time()
df = spark.read.parquet(data_path)

# 3. Force an action to distribute across partitions and count rows
total_rows = df.count()
end_time = time.time()

print("\n" + "="*50)
print(f"Total Rows Ingested: {total_rows:,}")
print(f"Total Partitions: {df.rdd.getNumPartitions()}")
print(f"Execution Time: {round(end_time - start_time, 2)} seconds")
print("="*50 + "\n")

# 4. Print the schema to see our available columns for the reduction algorithm
df.printSchema()

spark.stop()