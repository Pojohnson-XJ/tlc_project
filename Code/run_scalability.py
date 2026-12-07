import time
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Safe for terminal / SSH runs without GUI
import matplotlib.pyplot as plt

from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier

# ==========================================
# CONFIGURATION
# ==========================================
DATA_PATH = "fdr2_reduced_data.parquet"  # 26M preprocessed rows
REPEATS = 3  # Set to 3 for a ~25-40 min run; increase to 5 or 10 if running overnight

FEATURE_COLS = [
    "congestion_surcharge",
    "pickup_hour",
    "driver_pay",
    "trip_miles",
    "trip_time",
    "base_passenger_fare",
]

# Fixed algorithm (NO Cross-Validation) per Week 07 "ALGORITHM FIXED" rule
FIXED_TREES = 20
FIXED_DEPTH = 6


def run_single_trial(fraction, num_cores, partitions):
    """Runs one isolated trial and returns (total_time, compute_time, overhead_time)."""
    start_total = time.time()

    spark = (
        SparkSession.builder
        .appName(f"Scalability_c{num_cores}_f{int(fraction*100)}")
        .master(f"local[{num_cores}]")
        .config("spark.driver.memory", "22g")
        .config("spark.driver.maxResultSize", "4g")
        .config("spark.sql.shuffle.partitions", str(partitions))
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        # --- 1. OVERHEAD: Read, sample, assemble, and materialize cache ---
        df = spark.read.parquet(DATA_PATH)
        valid_cols = [c for c in FEATURE_COLS if c in df.columns]

        if fraction < 1.0:
            df = df.sample(withReplacement=False, fraction=fraction, seed=42)

        assembler = VectorAssembler(
            inputCols=valid_cols,
            outputCol="features",
            handleInvalid="skip",
        )
        ready_df = (
            assembler.transform(df)
            .select("features", "is_tipped")
            .repartition(partitions)
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        # Force materialization so disk I/O + partitioning stay strictly inside overhead
        row_count = ready_df.count()
        end_overhead = time.time()

        # --- 2. ISOLATED COMPUTATION: Pure Random Forest training ---
        rf = RandomForestClassifier(
            labelCol="is_tipped",
            featuresCol="features",
            numTrees=FIXED_TREES,
            maxDepth=FIXED_DEPTH,
            seed=42,
            maxMemoryInMB=512,
        )

        start_compute = time.time()
        _ = rf.fit(ready_df)
        end_compute = time.time()

        ready_df.unpersist()

        overhead_time = end_overhead - start_total
        compute_time = end_compute - start_compute
        total_time = end_compute - start_total
        return total_time, compute_time, overhead_time, row_count

    finally:
        spark.stop()


def run_averaged(fraction, num_cores, partitions, repeats=REPEATS):
    totals, computes, overheads = [], [], []
    rows = 0
    for r in range(repeats):
        tot, comp, ovh, rows = run_single_trial(fraction, num_cores, partitions)
        totals.append(tot)
        computes.append(comp)
        overheads.append(ovh)
        print(
            f"    Trial {r+1}/{repeats} | Cores={num_cores} | Frac={int(fraction*100)}% "
            f"| Total={tot:.2f}s | Compute={comp:.2f}s | Overhead={ovh:.2f}s"
        )
    return {
        "cores": num_cores,
        "data_pct": int(fraction * 100),
        "rows": rows,
        "total_time": sum(totals) / len(totals),
        "compute_time": sum(computes) / len(computes),
        "overhead_time": sum(overheads) / len(overheads),
    }


def main():
    # ==========================================================
    # EXPERIMENT 1: SPEED-UP (Data Fixed at 40%, Varying Cores)
    # If nproc >= 8, you can change speedup_cores to [1, 2, 4, 8]
    # ==========================================================
    print("\n[+] EXPERIMENT 1: SPEED-UP (Fixed 40% of 26M rows)")
    speedup_cores = [1, 2, 4, 8]
    speedup_rows = [run_averaged(0.40, c, partitions=16) for c in speedup_cores]
    df_speed = pd.DataFrame(speedup_rows)
    df_speed["speedup_overall"] = df_speed["total_time"].iloc[0] / df_speed["total_time"]
    df_speed["speedup_no_overhead"] = df_speed["compute_time"].iloc[0] / df_speed["compute_time"]
    df_speed.to_csv("results_speedup.csv", index=False)
    print(df_speed.to_string(index=False))

    # ==========================================================
    # EXPERIMENT 2: SIZE-UP (Cores Fixed at 4, Varying Data %)
    # ==========================================================
    print("\n[+] EXPERIMENT 2: SIZE-UP (Fixed 4 cores)")
    sizeup_fracs = [0.20, 0.40, 0.60, 0.80, 1.00]
    sizeup_rows = [run_averaged(f, num_cores=4, partitions=16) for f in sizeup_fracs]
    df_size = pd.DataFrame(sizeup_rows)
    df_size["sizeup_overall"] = df_size["total_time"] / df_size["total_time"].iloc[0]
    df_size["sizeup_no_overhead"] = df_size["compute_time"] / df_size["compute_time"].iloc[0]
    df_size.to_csv("results_sizeup.csv", index=False)
    print(df_size.to_string(index=False))

    # ==========================================================
    # EXPERIMENT 3: SCALE-UP (Proportional Cores + Data + Partitions)
    # 1 core @ 25% (4 parts) -> 2 cores @ 50% (8 parts) -> 4 cores @ 100% (16 parts)
    # ==========================================================
    print("\n[+] EXPERIMENT 3: SCALE-UP (Proportional Cores & Data)")
    scale_pairs = [(1, 0.25, 4), (2, 0.50, 8), (4, 1.00, 16)]
    scaleup_rows = [run_averaged(f, c, p) for c, f, p in scale_pairs]
    df_scale = pd.DataFrame(scaleup_rows)
    df_scale["scaleup_overall"] = df_scale["total_time"].iloc[0] / df_scale["total_time"]
    df_scale["scaleup_no_overhead"] = df_scale["compute_time"].iloc[0] / df_scale["compute_time"]
    df_scale.to_csv("results_scaleup.csv", index=False)
    print(df_scale.to_string(index=False))

    # ==========================================================
    # GENERATE CHARTS (Ready for Slides & Report)
    # ==========================================================
    # 1. Speed-Up Chart
    plt.figure(figsize=(7, 4.5))
    plt.plot(df_speed["cores"], df_speed["cores"], "--", color="#94A3B8", label="Ideal Linear")
    plt.plot(df_speed["cores"], df_speed["speedup_overall"], "o-", color="#0B1F3A", linewidth=2.5, label="Overall Runtime")
    plt.plot(df_speed["cores"], df_speed["speedup_no_overhead"], "s-", color="#C88A04", linewidth=2.5, label="Without Overhead")
    plt.xlabel("Number of Cores")
    plt.ylabel("Speed-Up")
    plt.title("Speed-Up vs. Number of Cores (Fixed 40% Reduced Data)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig("chart_speedup.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Size-Up Chart
    plt.figure(figsize=(7, 4.5))
    ideal_size = df_size["data_pct"] / df_size["data_pct"].iloc[0]
    plt.plot(df_size["data_pct"], ideal_size, "--", color="#94A3B8", label="Ideal Linear")
    plt.plot(df_size["data_pct"], df_size["sizeup_overall"], "o-", color="#0B1F3A", linewidth=2.5, label="Overall Runtime")
    plt.plot(df_size["data_pct"], df_size["sizeup_no_overhead"], "s-", color="#C88A04", linewidth=2.5, label="Without Overhead")
    plt.xlabel("Dataset Size (% of 26M Reduced Slice)")
    plt.ylabel("Size-Up")
    plt.title("Size-Up vs. Dataset Size (Fixed 4 Cores)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig("chart_sizeup.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 3. Scale-Up Chart
    plt.figure(figsize=(7, 4.5))
    labels = [f"{c}c / {p}%" for c, p in zip(df_scale["cores"], df_scale["data_pct"])]
    plt.axhline(1.0, linestyle="--", color="#94A3B8", label="Ideal Scale-Up (1.0)")
    plt.plot(labels, df_scale["scaleup_overall"], "o-", color="#0B1F3A", linewidth=2.5, label="Overall Runtime")
    plt.plot(labels, df_scale["scaleup_no_overhead"], "s-", color="#C88A04", linewidth=2.5, label="Without Overhead")
    plt.ylim(0, 1.25)
    plt.xlabel("Configuration (Cores / Data %)")
    plt.ylabel("Scale-Up")
    plt.title("Scale-Up Efficiency (Proportional Cores & Data)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig("chart_scaleup.png", dpi=200, bbox_inches="tight")
    plt.close()

    print("\n[+] Done! Generated CSVs and PNG charts in ~/tlc_project:")
    print("    - results_speedup.csv / chart_speedup.png")
    print("    - results_sizeup.csv  / chart_sizeup.png")
    print("    - results_scaleup.csv / chart_scaleup.png")


if __name__ == "__main__":
    main()