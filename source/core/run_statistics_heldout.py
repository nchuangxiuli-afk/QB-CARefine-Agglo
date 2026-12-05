from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from paper_suite_common import RESULT_ROOT, SELECTED_12, SOURCE_RUN, write_json

OUT_ROOT = RESULT_ROOT / "02_paired_statistics_and_heldout69"
OLD_METRICS = "/data/hxl/QB_HardIDK_83/results/comparison/subject_metrics.csv"
NEW_METRICS = SOURCE_RUN / "results/summary/subject_metrics_K40.csv"
METRICS = ["dice", "ari", "nmi", "precision", "recall", "jaccard"]
BASELINES = [
    ("QuickBundles", "natural"),
    ("MiniBatchKMeans", "40"),
    ("RecoBundles", "reference"),
]


def paired_task(task: tuple[str, str, str]) -> dict[str, object]:
    method, k_value, metric = task
    old = pd.read_csv(OLD_METRICS)
    new = pd.read_csv(NEW_METRICS)
    baseline = old[
        (old["method"] == method)
        & (old["K"].astype(str) == str(k_value))
        & (old["set"] == "common_test")
    ][["subject_id", metric]].rename(columns={metric: "baseline"})
    current = new[["subject_id", metric]].rename(columns={metric: "current"})
    paired = current.merge(baseline, on="subject_id", how="inner").sort_values(
        "subject_id"
    )
    delta = paired["current"].to_numpy() - paired["baseline"].to_numpy()
    seed = 1110 + METRICS.index(metric) * 100 + BASELINES.index((method, k_value))
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
    if np.allclose(delta, 0):
        statistic, p_value = 0.0, 1.0
    else:
        test = wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
        statistic, p_value = float(test.statistic), float(test.pvalue)
    return {
        "baseline": method,
        "baseline_K": k_value,
        "metric": metric,
        "n": len(paired),
        "baseline_mean": float(paired["baseline"].mean()),
        "current_mean": float(paired["current"].mean()),
        "mean_delta": float(delta.mean()),
        "bootstrap_95ci_low": float(np.percentile(bootstrap, 2.5)),
        "bootstrap_95ci_high": float(np.percentile(bootstrap, 97.5)),
        "wilcoxon_statistic": statistic,
        "wilcoxon_p": p_value,
        "subjects_improved": int(np.sum(delta > 0)),
        "subjects_tied": int(np.sum(delta == 0)),
        "subjects_worse": int(np.sum(delta < 0)),
    }


def heldout_tables() -> None:
    old = pd.read_csv(OLD_METRICS)
    new = pd.read_csv(NEW_METRICS)
    selected = set(SELECTED_12)
    heldout = sorted(set(new["subject_id"]) - selected)
    (OUT_ROOT / "parameter_selection_12_subjects.txt").write_text(
        "\n".join(SELECTED_12) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "heldout_69_subjects.txt").write_text(
        "\n".join(heldout) + "\n", encoding="utf-8"
    )
    current = new[new["subject_id"].isin(heldout)].copy()
    current["analysis_method"] = "QB-HardIDK-Agglo_current_best"
    frames = [current]
    for method, k_value in BASELINES:
        block = old[
            (old["method"] == method)
            & (old["K"].astype(str) == str(k_value))
            & (old["set"] == "common_test")
            & (old["subject_id"].isin(heldout))
        ].copy()
        block["analysis_method"] = method
        frames.append(block)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined.to_csv(OUT_ROOT / "heldout69_subject_metrics.csv", index=False)
    aggregate = (
        combined.groupby("analysis_method")[METRICS]
        .agg(["mean", "std", "median", "count"])
        .reset_index()
    )
    aggregate.columns = [
        "_".join(str(x) for x in column if str(x))
        if isinstance(column, tuple)
        else str(column)
        for column in aggregate.columns
    ]
    aggregate.to_csv(OUT_ROOT / "heldout69_aggregate_metrics.csv", index=False)
    write_json(
        OUT_ROOT / "heldout_definition.json",
        {
            "parameter_selection_subject_count": len(SELECTED_12),
            "heldout_subject_count": len(heldout),
            "parameter_selection_subjects": SELECTED_12,
            "heldout_subjects": heldout,
            "rule": "81 common-test subjects minus the fixed 12 parameter-selection subjects",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tasks = [
        (method, k_value, metric)
        for method, k_value in BASELINES
        for metric in METRICS
    ]
    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(paired_task, task): task for task in tasks}
        for future in as_completed(futures):
            rows.append(future.result())
    comparisons = pd.DataFrame(rows).sort_values(["baseline", "metric"])
    comparisons.to_csv(OUT_ROOT / "paired_comparisons_81.csv", index=False)
    heldout_tables()
    write_json(
        OUT_ROOT / "run_status.json",
        {
            "status": "finished",
            "workers": args.workers,
            "paired_task_count": len(tasks),
            "outputs": [
                "paired_comparisons_81.csv",
                "heldout69_subject_metrics.csv",
                "heldout69_aggregate_metrics.csv",
            ],
        },
    )
    print(json.dumps({"status": "finished", "tasks": len(tasks)}, indent=2))


if __name__ == "__main__":
    main()
