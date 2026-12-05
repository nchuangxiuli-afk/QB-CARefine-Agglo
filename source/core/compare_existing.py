from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


OLD = Path("/data/hxl/QB_HardIDK_83/results/comparison/subject_metrics.csv")
NEW = Path(
    "/data/hxl/QB_HardIDK_83_runs/"
    "qb8_hr020_nc3_lcr060_bct020_K40_w5_20260717/"
    "results/summary/subject_metrics_K40.csv"
)
METRICS = ("dice", "ari", "nmi", "jaccard")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


old_rows = [
    row
    for row in read_rows(OLD)
    if row["method"] == "QB-HardIDK-Agglo" and row["set"] == "common_test"
]
new_rows = read_rows(NEW)

old_by_k: dict[str, list[dict[str, str]]] = {}
for row in old_rows:
    old_by_k.setdefault(row["K"], []).append(row)

summary: dict[str, object] = {"old_common_test_by_K": {}}
for k in sorted(old_by_k, key=float):
    rows = old_by_k[k]
    summary["old_common_test_by_K"][k] = {
        "n": len(rows),
        **{metric: float(np.mean([float(row[metric]) for row in rows])) for metric in METRICS},
    }

old40 = {row["subject_id"]: row for row in old_by_k["40"]}
new40 = {row["subject_id"]: row for row in new_rows}
common = sorted(set(old40) & set(new40))
summary["subject_alignment"] = {
    "old_n": len(old40),
    "new_n": len(new40),
    "paired_n": len(common),
    "old_only": sorted(set(old40) - set(new40)),
    "new_only": sorted(set(new40) - set(old40)),
}
old_runtime = np.asarray([float(old40[s]["runtime_seconds"]) for s in common])
new_runtime = np.asarray([float(new40[s]["runtime_seconds"]) for s in common])
summary["runtime_seconds"] = {
    "old_mean": float(old_runtime.mean()),
    "new_mean": float(new_runtime.mean()),
    "new_over_old_ratio": float(new_runtime.mean() / old_runtime.mean()),
}

rng = np.random.default_rng(1110)
comparison: dict[str, object] = {}
for metric in METRICS:
    old_values = np.asarray([float(old40[s][metric]) for s in common])
    new_values = np.asarray([float(new40[s][metric]) for s in common])
    delta = new_values - old_values
    boot = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
    test = wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
    comparison[metric] = {
        "old_mean": float(old_values.mean()),
        "new_mean": float(new_values.mean()),
        "mean_delta": float(delta.mean()),
        "relative_change_percent": float(delta.mean() / old_values.mean() * 100),
        "subjects_improved": int((delta > 0).sum()),
        "subjects_tied": int((delta == 0).sum()),
        "subjects_worse": int((delta < 0).sum()),
        "paired_bootstrap_95ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "wilcoxon_statistic": float(test.statistic),
        "wilcoxon_p": float(test.pvalue),
    }
summary["new_vs_old_K40"] = comparison

print(json.dumps(summary, ensure_ascii=False, indent=2))
