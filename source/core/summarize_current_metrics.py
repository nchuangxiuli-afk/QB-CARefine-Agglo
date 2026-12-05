import json
from pathlib import Path

import pandas as pd

from config import RESULT_ROOT


def main():
    path = RESULT_ROOT / "comparison" / "subject_metrics.csv"
    df = pd.read_csv(path)
    metrics = [
        "dice", "ari", "nmi", "purity", "precision", "recall", "jaccard",
        "runtime_seconds", "peak_memory_mb", "predicted_cluster_count",
    ]
    methods = ["QuickBundles", "MiniBatchKMeans", "QB-HardIDK-Agglo", "RecoBundles"]
    formal = df[(df["set"] == "common_test") & df["method"].isin(methods)]
    summary = formal.groupby(["method", "K"], dropna=False)[metrics].agg(["mean", "std", "count"])
    print(summary.round(4).to_string())
    reco_root = RESULT_ROOT / "comparison" / "recobundles_fixed_reference"
    reco_runtime = []
    for completed in reco_root.glob("*/completed.json"):
        runtime = completed.parent / "runtime.json"
        if runtime.exists():
            reco_runtime.append(float(json.loads(runtime.read_text())["wall_seconds"]))
    if reco_runtime:
        s = pd.Series(reco_runtime)
        print("\nRecoBundles completed-runtime summary")
        print(s.agg(["count", "mean", "std", "median", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
