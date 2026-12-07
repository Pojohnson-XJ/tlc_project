import os
import time
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml import Pipeline

spark = SparkSession.builder \
    .appName("FDR2-BD_Optimized_Evaluation") \
    .master("local[4]") \
    .config("spark.executor.memory", "32g") \
    .config("spark.driver.memory", "16g") \
    .config("spark.network.timeout", "800s") \
    .config("spark.executor.heartbeatInterval", "100s") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("[+] Loading the reduced dataset...")
data_path = os.path.expanduser("~/tlc_project/fdr2_reduced_data.parquet")
df = spark.read.parquet(data_path)

# 1. THE COLLINEARITY FIX: Bring back the core distance and financial metrics
input_cols = [
    "congestion_surcharge", "pickup_hour", "driver_pay", 
    "trip_miles", "trip_time", "base_passenger_fare"
]
assembler = VectorAssembler(inputCols=input_cols, outputCol="features", handleInvalid="skip")

# 2. THE ALGORITHM UPGRADE: Deeper trees, larger forests
rf = RandomForestClassifier(featuresCol="features", labelCol="is_tipped", seed=42)
pipeline = Pipeline(stages=[assembler, rf])

print("[+] Configuring Aggressive Distributed 5-Fold Grid Search...")

# We are pushing the GPUs harder here to find complex non-linear patterns
paramGrid = ParamGridBuilder() \
    .addGrid(rf.numTrees, [40, 55]) \
    .addGrid(rf.maxDepth, [10, 12]) \
    .build()

evaluator = MulticlassClassificationEvaluator(labelCol="is_tipped", predictionCol="prediction", metricName="accuracy")

crossval = CrossValidator(estimator=pipeline,
                          estimatorParamMaps=paramGrid,
                          evaluator=evaluator,
                          numFolds=5, 
                          parallelism=2, 
                          seed=42)

print("\n[+] Initiating Heavy Distributed Training... ")
start_time = time.time()

cvModel = crossval.fit(df)
end_time = time.time()

predictions = cvModel.transform(df)
accuracy = evaluator.evaluate(predictions)

f1_evaluator = MulticlassClassificationEvaluator(labelCol="is_tipped", predictionCol="prediction", metricName="f1")
f1_score = f1_evaluator.evaluate(predictions)

print("\n" + "="*50)
print("OPTIMIZED K-FOLD RESULTS")
print("="*50)
print(f"  Best Max Depth:  {cvModel.bestModel.stages[-1].getOrDefault('maxDepth')}")
print(f"  Best Tree Count: {cvModel.bestModel.stages[-1].getOrDefault('numTrees')}")
print(f"  Model Accuracy:  {round(accuracy * 100, 2)}%")
print(f"  F1-Score:        {round(f1_score * 100, 2)}%")
print(f"  Total Run Time:  {round((end_time - start_time) / 60, 2)} minutes")
print("="*50 + "\n")

spark.stop()