from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path("/data/hxl/QB_HardIDK_83_runs/shuffled_input_validation_81_20260801")
NEW_MBK = ROOT / "outputs/minibatch_kmeans_shuffled/subjects"
NEW_CA = ROOT / "outputs/qb_carefine_shuffled/comparison/qb_carefine_agglo"
OLD_MBK = Path("/data/hxl/QB_HardIDK_83/results/comparison/MiniBatchKMeans/k40/subjects")
OLD_CA = Path(
    "/data/hxl/QB_HardIDK_83_runs/qb8_hr020_nc3_lcr060_bct020_K40_w5_20260717/"
    "results/comparison/qb_hardidk_agglo"
)
SUBJECTS = [line.strip() for line in (ROOT / "common_test_subjects.txt").read_text(
    encoding="utf-8-sig"
).splitlines() if line.strip()]
BUNDLES = ("MdLF_L", "MdLF_R", "OR_ML_L", "OR_ML_R", "SLF_L", "SLF_R")


def csv_by_name(path: Path, name_column: str) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row[name_column]: row for row in csv.DictReader(stream)}


def paired_ci(values: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(1110)
    n = len(values)
    means = np.empty(10000, dtype=float)
    for start in range(0, 10000, 1000):
        stop = start + 1000
        indices = rng.integers(0, n, size=(1000, n))
        means[start:stop] = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


records: dict[tuple[str, str, str], list[float]] = {}
for subject in SUBJECTS:
    tables = {
        ("MiniBatchKMeans", "old"): csv_by_name(OLD_MBK / subject / "per_class.csv", "class_name"),
        ("MiniBatchKMeans", "new"): csv_by_name(NEW_MBK / subject / "bundle_level_metrics.csv", "bundle_name"),
        ("QB-CARefine-Agglo", "old"): csv_by_name(OLD_CA / subject / "bundle_metrics_K40.csv", "bundle_name"),
        ("QB-CARefine-Agglo", "new"): csv_by_name(NEW_CA / subject / "bundle_metrics_K40.csv", "bundle_name"),
    }
    for method in ("MiniBatchKMeans", "QB-CARefine-Agglo"):
        for phase in ("old", "new"):
            table = tables[(method, phase)]
            missing = set(BUNDLES).difference(table)
            if missing:
                raise AssertionError(f"{subject}/{method}/{phase} missing {sorted(missing)}")
            for bundle in BUNDLES:
                row = table[bundle]
                precision_key = "precision" if method == "MiniBatchKMeans" and phase == "old" else "cluster_purity_precision"
                recall_key = "recall" if method == "MiniBatchKMeans" and phase == "old" else "original_bundle_recall"
                for metric, key in (("dice", "dice"), ("precision", precision_key), ("recall", recall_key)):
                    records.setdefault((method, phase, bundle, metric), []).append(float(row[key]))

rows: list[dict[str, object]] = []
for method in ("MiniBatchKMeans", "QB-CARefine-Agglo"):
    for bundle in BUNDLES:
        for metric in ("dice", "precision", "recall"):
            old = np.asarray(records[(method, "old", bundle, metric)], dtype=float)
            new = np.asarray(records[(method, "new", bundle, metric)], dtype=float)
            difference = new - old
            low, high = paired_ci(difference)
            rows.append({
                "method": method,
                "bundle": bundle,
                "metric": metric,
                "subject_count": len(old),
                "old_mean": float(old.mean()),
                "shuffled_mean": float(new.mean()),
                "mean_difference": float(difference.mean()),
                "ci_low": low,
                "ci_high": high,
                "improved_subjects": int(np.count_nonzero(difference > 1e-12)),
                "identical_subjects": int(np.count_nonzero(np.abs(difference) <= 1e-12)),
                "declined_subjects": int(np.count_nonzero(difference < -1e-12)),
                "max_abs_subject_difference": float(np.max(np.abs(difference))),
            })

analysis_root = ROOT / "analysis"
analysis_root.mkdir(parents=True, exist_ok=True)
with (analysis_root / "six_common_bundle_input_order_changes.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(analysis_root / "six_common_bundle_input_order_changes.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(rows, ensure_ascii=False, indent=2))
