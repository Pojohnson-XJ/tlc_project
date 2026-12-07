import time
from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# Update this path to match your reduced Parquet file location
DATA_PATH = "fdr2_reduced_data.parquet"

def main():
    start_total = time.time()

    # Single-node Spark configuration (1 unified JVM, 4 local CPU threads)
    # Note: In local mode, spark.driver.memory controls the entire JVM heap.
    spark = (
        SparkSession.builder
        .appName("FDR2_BD_KFold_SingleNode")
        .master("local[4]")
        .config("spark.driver.memory", "22g")
        .config("spark.driver.maxResultSize", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.memory.fraction", "0.75")
        .config("spark.memory.storageFraction", "0.3")
        .config("spark.network.timeout", "800s")
        .config("spark.executor.heartbeatInterval", "120s")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        print("[+] Loading FDR2-BD reduced dataset...")
        df = spark.read.parquet(DATA_PATH)

        # Retained vertical features + reintroduced trip metrics for collinearity fix
        candidate_features = [
            "congestion_surcharge",
            "pickup_hour",
            "driver_pay",
            "trip_miles",
            "trip_time",
            "base_passenger_fare",
        ]
        feature_cols = [c for c in candidate_features if c in df.columns]
        print(f"[+] Using feature columns: {feature_cols}")

        # Assemble feature vector ONCE before CV (avoids repeating assembly across all 20 fits)
        assembler = VectorAssembler(
            inputCols=feature_cols,
            outputCol="features",
            handleInvalid="skip",
        )
        ml_df = assembler.transform(df).select("features", "is_tipped")

        # 80/20 Train/Test Split with disk-spill safety for 32GB RAM
        train_df, test_df = ml_df.randomSplit([0.8, 0.2], seed=42)
        train_df = train_df.repartition(16).persist(StorageLevel.MEMORY_AND_DISK)
        test_df = test_df.persist(StorageLevel.MEMORY_AND_DISK)

        # Materialize cache so data loading is isolated from training time
        train_count = train_df.count()
        test_count = test_df.count()
        overhead_time = time.time() - start_total
        print(f"[+] Data ready | Train: {train_count:,} rows | Test: {test_count:,} rows | Overhead: {overhead_time:.2f}s")

        # Random Forest & RAM-safe hyperparameter grid
        rf = RandomForestClassifier(
            labelCol="is_tipped",
            featuresCol="features",
            seed=42,
            maxMemoryInMB=512,
        )

        param_grid = (
            ParamGridBuilder()
            .addGrid(rf.numTrees, [35, 50])
            .addGrid(rf.maxDepth, [8, 10])
            .build()
        )

        f1_evaluator = MulticlassClassificationEvaluator(
            labelCol="is_tipped",
            predictionCol="prediction",
            metricName="f1",
        )

        # parallelism=1 lets all 4 local threads focus on 1 model at a time,
        # cutting peak RAM usage in half compared to parallelism=2.
        cv = CrossValidator(
            estimator=rf,
            estimatorParamMaps=param_grid,
            evaluator=f1_evaluator,
            numFolds=5,
            parallelism=1,
            seed=42,
        )

        print("[+] Starting single-node 5-fold Cross-Validation...")
        start_compute = time.time()
        cv_model = cv.fit(train_df)
        compute_time = time.time() - start_compute

        best_model = cv_model.bestModel
        best_trees = best_model.getOrDefault("numTrees")
        best_depth = best_model.getOrDefault("maxDepth")

        # Final evaluation on held-out test set
        predictions = best_model.transform(test_df)

        acc_eval = MulticlassClassificationEvaluator(labelCol="is_tipped", metricName="accuracy")
        prec_eval = MulticlassClassificationEvaluator(labelCol="is_tipped", metricName="weightedPrecision")
        rec_eval = MulticlassClassificationEvaluator(labelCol="is_tipped", metricName="weightedRecall")

        accuracy = acc_eval.evaluate(predictions)
        f1_score = f1_evaluator.evaluate(predictions)
        precision = prec_eval.evaluate(predictions)
        recall = rec_eval.evaluate(predictions)

        print("\n================ FINAL SINGLE-NODE RESULTS ================")
        print(f"Best Hyperparameters : numTrees={best_trees}, maxDepth={best_depth}")
        print(f"Test Accuracy        : {accuracy * 100:.2f}%")
        print(f"Test F1-Score        : {f1_score * 100:.2f}%")
        print(f"Weighted Precision   : {precision * 100:.2f}%")
        print(f"Weighted Recall      : {recall * 100:.2f}%")
        print(f"Isolated Compute Time: {compute_time:.2f}s")
        print(f"Total Runtime        : {time.time() - start_total:.2f}s")
        print("\nFeature Importances:")
        for col_name, score in zip(feature_cols, best_model.featureImportances):
            print(f"  - {col_name:<22}: {score * 100:.2f}%")
        print("===========================================================")

        train_df.unpersist()
        test_df.unpersist()

    finally:
        spark.stop()

if __name__ == "__main__":
    main()