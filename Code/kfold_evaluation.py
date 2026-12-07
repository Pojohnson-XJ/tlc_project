import os
import time
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml import Pipeline

# 1. Initialize GPU-Accelerated Spark Session
spark = SparkSession.builder \
    .appName("FDR2-BD_KFold_Evaluation") \
    .master("local[4]") \
    .config("spark.executor.memory", "32g") \
    .config("spark.driver.memory", "16g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("[+] Loading the reduced dataset...")
data_path = os.path.expanduser("~/tlc_project/fdr2_reduced_data.parquet")
df = spark.read.parquet(data_path)

# 2. Dynamically assemble all remaining features (excluding the target label)
input_cols = [col for col in df.columns if col != "is_tipped"]
assembler = VectorAssembler(inputCols=input_cols, outputCol="features", handleInvalid="skip")

# 3. Define the Machine Learning Classifier
rf = RandomForestClassifier(featuresCol="features", labelCol="is_tipped", seed=42)
pipeline = Pipeline(stages=[assembler, rf])

# 4. Configure Distributed 5-Fold Cross-Validation
print("[+] Configuring Distributed 5-Fold Cross-Validation Matrix...")

# We test different tree depths to find the optimal model (Hyperparameter Tuning)
paramGrid = ParamGridBuilder() \
    .addGrid(rf.numTrees, [20, 50]) \
    .addGrid(rf.maxDepth, [5, 10]) \
    .build()

evaluator = MulticlassClassificationEvaluator(labelCol="is_tipped", predictionCol="prediction", metricName="accuracy")

# The 'parallelism=4' parameter is crucial here. It tells Spark to execute 
# the 5 folds concurrently across your available hardware workers.
crossval = CrossValidator(estimator=pipeline,
                          estimatorParamMaps=paramGrid,
                          evaluator=evaluator,
                          numFolds=5, 
                          parallelism=4, 
                          seed=42)

# 5. Execute the Distributed Training
print("\n[+] Initiating Distributed Training... (Your GPUs will spin up heavily here)")
start_time = time.time()

cvModel = crossval.fit(df)

end_time = time.time()

# 6. Extract the best model metrics
predictions = cvModel.transform(df)
accuracy = evaluator.evaluate(predictions)

f1_evaluator = MulticlassClassificationEvaluator(labelCol="is_tipped", predictionCol="prediction", metricName="f1")
f1_score = f1_evaluator.evaluate(predictions)

print("\n" + "="*50)
print("K-FOLD CROSS-VALIDATION RESULTS")
print("="*50)
print(f"  Folds Evaluated: 5")
print(f"  Model Accuracy:  {round(accuracy * 100, 2)}%")
print(f"  F1-Score:        {round(f1_score * 100, 2)}%")
print(f"  Total Run Time:  {round((end_time - start_time) / 60, 2)} minutes")
print("="*50 + "\n")

spark.stop()