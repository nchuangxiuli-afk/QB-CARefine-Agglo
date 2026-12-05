from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


METRICS = [
    "dice", "ari", "nmi", "jaccard", "purity", "precision", "recall",
    "algorithm_time_seconds", "peak_memory_mb", "predicted_cluster_count",
]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_mean_ci(values: np.ndarray, seed: int = 1110, iterations: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), size=(iterations, len(values)))]
    means = sampled.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def load_existing_comparison(path: Path, subjects: set[str]) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = []
    for row in rows:
        if row.get("subject_id") not in subjects or row.get("set") != "common_test":
            continue
        method = row.get("method", "")
        k = row.get("K", "")
        if method == "MiniBatchKMeans" and k != "40":
            continue
        if method in {"QB-HardIDK-Agglo", "QB-CARefine-Agglo"} and k != "40":
            continue
        if method == "QuickBundles":
            continue
        if method in {"QB-HardIDK-Agglo", "QB-CARefine-Agglo"}:
            continue
        selected.append(row)
    return selected


def load_main_method(path: Path, subjects: set[str]) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = [row for row in rows if row.get("subject_id") in subjects]
    if len(selected) != len(subjects):
        raise RuntimeError(
            f"Main-method source must contain all {len(subjects)} subjects; found {len(selected)}"
        )
    for row in selected:
        row["method"] = "QB-CARefine-Agglo"
    return selected


def method_summary(rows: list[dict[str, Any]], method: str, seed: int = 1110) -> dict[str, Any]:
    output: dict[str, Any] = {"method": method, "subject_count": len(rows)}
    source_names = {
        "algorithm_time_seconds": "runtime_seconds",
        "peak_memory_mb": "peak_memory_mb",
    }
    for metric in METRICS:
        source = metric if rows and metric in rows[0] else source_names.get(metric, metric)
        values = np.asarray([
            float(row[source]) for row in rows
            if row.get(source) not in (None, "", "nan", "NaN")
        ], dtype=float)
        if len(values) == 0:
            output[f"{metric}_mean"] = np.nan
            output[f"{metric}_median"] = np.nan
            output[f"{metric}_ci_low"] = np.nan
            output[f"{metric}_ci_high"] = np.nan
            continue
        low, high = bootstrap_mean_ci(values, seed=seed)
        output[f"{metric}_mean"] = float(values.mean())
        output[f"{metric}_median"] = float(np.median(values))
        output[f"{metric}_ci_low"] = low
        output[f"{metric}_ci_high"] = high
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--comparison-source",
        type=Path,
        default=Path("/data/hxl/QB_HardIDK_83/results/comparison/subject_metrics.csv"),
    )
    parser.add_argument(
        "--main-method-source",
        type=Path,
        default=Path(
            "/data/hxl/QB_HardIDK_83_runs/"
            "qb8_hr020_nc3_lcr060_bct020_K40_w5_20260717/"
            "results/summary/subject_metrics_K40.csv"
        ),
    )
    args = parser.parse_args()

    manifest = json.loads((args.root / "experiment_manifest.json").read_text(encoding="utf-8"))
    subjects = list(manifest["subjects"])
    threshold = float(manifest["config"]["threshold_mm"])
    threshold_tag = f"thr{threshold:g}"
    rows = []
    failed = []
    for subject in subjects:
        result_path = args.root / "subjects" / subject / "result.json"
        failure_path = args.root / "subjects" / subject / "failed.json"
        if result_path.exists():
            rows.append(json.loads(result_path.read_text(encoding="utf-8")))
        elif failure_path.exists():
            failed.append(json.loads(failure_path.read_text(encoding="utf-8")))
        else:
            failed.append({"subject_id": subject, "status": "missing", "error": "No result or failure file"})

    summary_dir = args.root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_csv(summary_dir / f"QuickBundles_{threshold_tag}_81_subject_metrics.csv", rows)
    write_csv(summary_dir / "failed_subjects.csv", failed)
    if len(rows) != 81 or failed:
        raise RuntimeError(f"Expected 81 successful subjects, found {len(rows)}; failures/missing={len(failed)}")

    new_summary = method_summary(
        rows, f"QuickBundles (MDF_12points, threshold={threshold:g} mm)"
    )
    write_csv(summary_dir / f"QuickBundles_{threshold_tag}_81_summary.csv", [new_summary])

    comparison_rows = load_existing_comparison(args.comparison_source, set(subjects))
    comparison_rows.extend(load_main_method(args.main_method_source, set(subjects)))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in comparison_rows:
        method = row["method"]
        grouped.setdefault(method, []).append(row)
    comparison_summary = [new_summary]
    for method, items in sorted(grouped.items()):
        comparison_summary.append(method_summary(items, method))
    write_csv(
        summary_dir / f"main_method_comparison_with_QuickBundles_{threshold_tag}.csv",
        comparison_summary,
    )

    bundle_rows: list[dict[str, Any]] = []
    for subject in subjects:
        path = args.root / "subjects" / subject / "bundle_level_metrics.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                row = {"subject_id": subject, **row}
                bundle_rows.append(row)
    write_csv(summary_dir / f"QuickBundles_{threshold_tag}_81_bundle_metrics.csv", bundle_rows)

    s = new_summary
    report = f"""# QuickBundles阈值{threshold:g} mm的81名主体测试被试结果

## 实验配置

- 方法：QuickBundles
- 距离：MDF_12points
- 阈值：{threshold:g} mm
- 流线预处理：重采样至32点并进行端点字典序方向统一
- 输入顺序：使用随机种子1110进行固定随机排列，聚类后映射回原始内部索引
- 被试：81名common_test被试；排除sub-1113与sub-1148
- 匹配：以原始交集流线数为目标的匈牙利一对一匹配
- 置信区间：10000次被试级percentile bootstrap，随机种子1110
- 运行时间：输入随机排列、QuickBundles聚类、成员映射及标签构建；不含读取、预处理、评价和写盘
- 内存：显式检查点记录的单进程最大RSS

## 主要结果

81名被试全部成功时，QuickBundles的宏平均Dice为{s['dice_mean']:.4f}（95% CI {s['dice_ci_low']:.4f}–{s['dice_ci_high']:.4f}），ARI为{s['ari_mean']:.4f}，NMI为{s['nmi_mean']:.4f}，Jaccard为{s['jaccard_mean']:.4f}，Precision为{s['precision_mean']:.4f}，Recall为{s['recall_mean']:.4f}。平均算法时间为{s['algorithm_time_seconds_mean']:.1f} s/被试，中位时间为{s['algorithm_time_seconds_median']:.1f} s/被试；自然簇数平均为{s['predicted_cluster_count_mean']:.1f}。

## 解释边界

QuickBundles输出由阈值决定的自然簇数，而MiniBatchKMeans和QB-CARefine-Agglo固定为K=40，因此该结果作为几何聚类参考，不应解释为完全同任务、同簇数的直接优劣比较。
"""
    (summary_dir / f"QuickBundles_{threshold_tag}_81_report.md").write_text(
        report, encoding="utf-8"
    )
    print(json.dumps({
        "subjects": len(rows),
        "failures": len(failed),
        "dice_mean": s["dice_mean"],
        "ari_mean": s["ari_mean"],
        "nmi_mean": s["nmi_mean"],
        "jaccard_mean": s["jaccard_mean"],
        "runtime_mean": s["algorithm_time_seconds_mean"],
        "cluster_count_mean": s["predicted_cluster_count_mean"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
