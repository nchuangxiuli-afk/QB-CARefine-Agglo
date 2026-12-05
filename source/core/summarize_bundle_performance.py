import pandas as pd

from config import RESULT_ROOT


def main():
    df = pd.read_csv(RESULT_ROOT / "comparison" / "bundle_metrics.csv")
    df = df[df["subject_id"].isin((RESULT_ROOT / "common_test_subjects.txt").read_text().split())]
    configs = [
        ("QuickBundles", "natural"),
        ("MiniBatchKMeans", "50"),
        ("QB-HardIDK-Agglo", "40"),
        ("RecoBundles", "reference"),
    ]
    for method, k in configs:
        part = df[(df["method"] == method) & (df["K"].astype(str) == k)]
        summary = part.groupby("bundle_name").agg(
            dice=("dice", "mean"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            jaccard=("jaccard", "mean"),
            mean_size=("bundle_size", "mean"),
            n=("subject_id", "nunique"),
        ).sort_values("dice", ascending=False)
        print(f"\n## {method} K={k} rows={len(part)} subjects={part.subject_id.nunique()}")
        print(summary.head(10).round(4).to_string())
        print("BOTTOM")
        print(summary.tail(5).round(4).to_string())


if __name__ == "__main__":
    main()
