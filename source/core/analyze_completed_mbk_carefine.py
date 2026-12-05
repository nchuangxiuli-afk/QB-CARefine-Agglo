from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon


ROOT = Path("/data/hxl/QB_HardIDK_83_runs/shuffled_input_validation_81_20260801")
NEW_MBK = ROOT / "outputs" / "minibatch_kmeans_shuffled" / "subjects"
NEW_CA = ROOT / "outputs" / "qb_carefine_shuffled" / "comparison" / "qb_carefine_agglo"
OLD_MBK = Path("/data/hxl/QB_HardIDK_83/results/comparison/MiniBatchKMeans/k40/subjects")
OLD_CA = Path(
    "/data/hxl/QB_HardIDK_83_runs/qb8_hr020_nc3_lcr060_bct020_K40_w5_20260717/"
    "results/comparison/qb_hardidk_agglo"
)
SUBJECTS = [line.strip() for line in (ROOT / "common_test_subjects.txt").read_text(
    encoding="utf-8-sig"
).splitlines() if line.strip()]
METRICS = ("dice", "ari", "nmi", "jaccard", "precision", "recall", "purity")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_one_csv(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.DictReader(stream))


def read_runtime(core: Path) -> float:
    with (core / "runtime_breakdown.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["stage"]: float(row["seconds"]) for row in csv.DictReader(stream)}
    return rows["total_algorithm_time"]


def old_mbk_jaccard(subject: str) -> float:
    path = OLD_MBK / subject / "per_class.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        dice = np.asarray([float(row["dice"]) for row in csv.DictReader(stream)], dtype=float)
    return float(np.mean(dice / np.maximum(2.0 - dice, 1e-12)))


def bootstrap_mean_ci(values: np.ndarray, seed: int = 1110, repetitions: int = 10000):
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(repetitions, dtype=float)
    for start in range(0, repetitions, 1000):
        stop = min(start + 1000, repetitions)
        indices = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    total = float(ranks.sum())
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / total)


def summarize(values: np.ndarray) -> dict:
    low, high = bootstrap_mean_ci(values)
    return {"mean": float(values.mean()), "ci_low": low, "ci_high": high}


new_mbk = {}
old_mbk = {}
new_ca = {}
old_ca = {}
for subject in SUBJECTS:
    new_mbk[subject] = read_json(NEW_MBK / subject / "result.json")
    old_row = read_one_csv(OLD_MBK / subject / "metrics.csv")
    old_mbk[subject] = {key: float(old_row[key]) for key in METRICS if key != "jaccard"}
    old_mbk[subject]["jaccard"] = old_mbk_jaccard(subject)
    old_mbk[subject]["runtime_seconds"] = float(old_row["runtime_seconds"])
    new_ca[subject] = read_json(NEW_CA / subject / "metrics_K40.json")
    old_ca[subject] = read_json(OLD_CA / subject / "metrics_K40.json")

summary_rows = []
for method, records, runtime_getter in (
    (
        "MiniBatchKMeans_shuffled",
        new_mbk,
        lambda subject: records[subject]["preprocessing_time_seconds"] + records[subject]["algorithm_time_seconds"],
    ),
    ("QB-CARefine-Agglo_shuffled", new_ca, lambda subject: read_runtime(NEW_CA / subject / "core")),
):
    for metric in METRICS:
        values = np.asarray([float(records[subject][metric]) for subject in SUBJECTS])
        row = {"method": method, "metric": metric, **summarize(values)}
        summary_rows.append(row)
    runtimes = np.asarray([float(runtime_getter(subject)) for subject in SUBJECTS])
    summary_rows.append(
        {
            "method": method,
            "metric": "runtime_seconds",
            **summarize(runtimes),
            "median": float(np.median(runtimes)),
        }
    )

comparison_rows = []
for metric in METRICS:
    ca = np.asarray([float(new_ca[subject][metric]) for subject in SUBJECTS])
    mbk = np.asarray([float(new_mbk[subject][metric]) for subject in SUBJECTS])
    difference = ca - mbk
    low, high = bootstrap_mean_ci(difference)
    test = wilcoxon(difference, alternative="two-sided", zero_method="wilcox")
    comparison_rows.append(
        {
            "comparison": "QB-CARefine-Agglo_shuffled_minus_MiniBatchKMeans_shuffled",
            "metric": metric,
            "carefine_mean": float(ca.mean()),
            "minibatch_mean": float(mbk.mean()),
            "mean_difference": float(difference.mean()),
            "ci_low": low,
            "ci_high": high,
            "positive_subjects": int(np.count_nonzero(difference > 1e-12)),
            "zero_subjects": int(np.count_nonzero(np.abs(difference) <= 1e-12)),
            "negative_subjects": int(np.count_nonzero(difference < -1e-12)),
            "wilcoxon_p": float(test.pvalue),
            "rank_biserial": rank_biserial(difference),
        }
    )

stability_rows = []
for method, new_records, old_records in (
    ("MiniBatchKMeans", new_mbk, old_mbk),
    ("QB-CARefine-Agglo", new_ca, old_ca),
):
    for metric in METRICS:
        new_values = np.asarray([float(new_records[subject][metric]) for subject in SUBJECTS])
        old_values = np.asarray([float(old_records[subject][metric]) for subject in SUBJECTS])
        difference = new_values - old_values
        low, high = bootstrap_mean_ci(difference)
        stability_rows.append(
            {
                "method": method,
                "metric": metric,
                "old_mean": float(old_values.mean()),
                "shuffled_mean": float(new_values.mean()),
                "mean_difference": float(difference.mean()),
                "ci_low": low,
                "ci_high": high,
                "improved_subjects": int(np.count_nonzero(difference > 1e-12)),
                "identical_subjects": int(np.count_nonzero(np.abs(difference) <= 1e-12)),
                "declined_subjects": int(np.count_nonzero(difference < -1e-12)),
                "max_abs_subject_difference": float(np.max(np.abs(difference))),
            }
        )


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


analysis_root = ROOT / "analysis"
write_csv(analysis_root / "completed_methods_summary.csv", summary_rows)
write_csv(analysis_root / "carefine_vs_minibatch_paired.csv", comparison_rows)
write_csv(analysis_root / "input_order_stability.csv", stability_rows)
report = {
    "subject_count": len(SUBJECTS),
    "summary": summary_rows,
    "paired_comparison": comparison_rows,
    "input_order_stability": stability_rows,
}
(analysis_root / "completed_methods_analysis.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(report, ensure_ascii=False, indent=2))
