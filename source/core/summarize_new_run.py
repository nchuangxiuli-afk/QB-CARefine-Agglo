from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import K_VALUES, QB_HARDIDK, RESULT_ROOT, RUN_ROOT


K = 40
METHOD = "QB-HardIDK-Agglo"
SUBJECT_ROOT = RESULT_ROOT / "comparison" / "qb_hardidk_agglo"
SUMMARY_ROOT = RESULT_ROOT / "summary"
METRICS = ("dice", "ari", "nmi", "purity", "precision", "recall", "jaccard")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_one_csv(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values: np.ndarray, seed: int = 1110, repeats: int = 10000) -> list[float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(repeats, len(values)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def main() -> None:
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    expected = [
        item.strip()
        for item in (RESULT_ROOT / "common_test_subjects.txt").read_text(encoding="utf-8").splitlines()
        if item.strip()
    ]
    subject_rows: list[dict] = []
    bundle_rows: list[dict] = []
    internal_rows: list[dict] = []
    runtime_rows: list[dict] = []
    failures: dict[str, str] = {}
    missing: list[str] = []
    parameter_hashes: list[str] = []
    parameter_mismatches: dict[str, dict] = {}

    for subject in expected:
        out = SUBJECT_ROOT / subject
        completed = out / "completed.json"
        metrics_path = out / f"metrics_K{K}.json"
        if not completed.exists() or not metrics_path.exists():
            failed_path = out / "failed.json"
            if failed_path.exists():
                failures[subject] = str(read_json(failed_path).get("error", "unknown error"))
            else:
                missing.append(subject)
            continue

        completed_record = read_json(completed)
        if completed_record.get("status") != "completed":
            failures[subject] = f"unexpected completed status: {completed_record.get('status')}"
            continue

        config_used = read_json(out / "config_used.json")
        # The runner's config_hash includes the subject identifier, so it is
        # intentionally different for every subject.  Validate only the
        # algorithm parameters shared by the full experiment.
        parameter_config = {key: config_used.get(key) for key in sorted(QB_HARDIDK)}
        expected_parameter_config = {key: QB_HARDIDK[key] for key in sorted(QB_HARDIDK)}
        parameter_hashes.append(
            hashlib.sha256(
                json.dumps(parameter_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        )
        if parameter_config != expected_parameter_config:
            parameter_mismatches[subject] = {
                key: {"expected": expected_parameter_config[key], "actual": parameter_config[key]}
                for key in expected_parameter_config
                if parameter_config[key] != expected_parameter_config[key]
            }
        metrics = read_json(metrics_path)
        runtime = read_json(out / "runtime.json")
        summary = read_one_csv(out / "core" / "subject_1148_summary.csv")
        subject_row = {
            "subject_id": subject,
            "method": METHOD,
            "K": K,
            "set": "common_test",
            **metrics,
            "runtime_seconds": float(runtime["wall_seconds"]),
            "peak_memory_mb": float(summary["peak_memory_mb"]),
        }
        subject_rows.append(subject_row)

        bundle_path = out / f"bundle_metrics_K{K}.csv"
        with bundle_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                bundle_rows.append({"subject_id": subject, "method": METHOD, "K": K, **row})

        internal = {
            "subject_id": subject,
            "method": METHOD,
            "K": K,
            **{
                key: value
                for key, value in summary.items()
                if key not in {"subject", "method", "dice", "f1", "ari", "nmi", "purity", "precision", "recall", "jaccard"}
            },
        }
        internal_rows.append(internal)

        breakdown = out / "core" / "runtime_breakdown.csv"
        with breakdown.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                runtime_rows.append({"subject_id": subject, **row})

    write_csv(SUMMARY_ROOT / "subject_metrics_K40.csv", subject_rows)
    write_csv(SUMMARY_ROOT / "bundle_metrics_K40.csv", bundle_rows)
    write_csv(SUMMARY_ROOT / "internal_metrics.csv", internal_rows)
    write_csv(SUMMARY_ROOT / "runtime_breakdown.csv", runtime_rows)

    aggregate: dict[str, object] = {
        "method": METHOD,
        "K": K,
        "expected_subjects": len(expected),
        "completed_subjects": len(subject_rows),
        "failed_subjects": len(failures),
        "missing_subjects": len(missing),
        "parameter_configuration": QB_HARDIDK,
        "metrics": {},
    }
    for metric in METRICS:
        values = np.asarray([float(row[metric]) for row in subject_rows], dtype=float)
        if len(values):
            aggregate["metrics"][metric] = {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "bootstrap_95ci": bootstrap_ci(values),
            }
    runtimes = np.asarray([float(row["runtime_seconds"]) for row in subject_rows], dtype=float)
    memories = np.asarray([float(row["peak_memory_mb"]) for row in subject_rows], dtype=float)
    aggregate["runtime"] = {
        "total_cpu_hours": float(runtimes.sum() / 3600.0) if len(runtimes) else None,
        "mean_seconds": float(runtimes.mean()) if len(runtimes) else None,
        "median_seconds": float(np.median(runtimes)) if len(runtimes) else None,
        "max_seconds": float(runtimes.max()) if len(runtimes) else None,
    }
    aggregate["memory"] = {
        "mean_peak_mb": float(memories.mean()) if len(memories) else None,
        "max_peak_mb": float(memories.max()) if len(memories) else None,
    }
    (SUMMARY_ROOT / "aggregate_metrics.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    unique_parameter_hashes = sorted(set(parameter_hashes))
    validation = {
        "status": "valid"
        if (
            len(subject_rows) == len(expected)
            and not failures
            and not missing
            and not parameter_mismatches
            and len(unique_parameter_hashes) == 1
        )
        else "incomplete",
        "expected_subject_count": len(expected),
        "completed_subject_count": len(subject_rows),
        "failed": failures,
        "missing": missing,
        "parameter_mismatches": parameter_mismatches,
        "unique_parameter_hashes": unique_parameter_hashes,
        "unique_parameter_hash_count": len(unique_parameter_hashes),
        "parameter_record_count": len(parameter_hashes),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (SUMMARY_ROOT / "validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metric_lines = []
    for metric in METRICS:
        row = aggregate["metrics"].get(metric)
        if row:
            metric_lines.append(
                f"| {metric} | {row['mean']:.6f} | {row['median']:.6f} | "
                f"[{row['bootstrap_95ci'][0]:.6f}, {row['bootstrap_95ci'][1]:.6f}] |"
            )
    report = f"""# QB-HardIDK-Agglo独立参数实验

## 实验配置

- 测试集合：81名common_test被试
- 并发进程：5
- K：40
- qb_threshold：8.0 mm
- hard_ratio：0.20
- neighbor_count：3
- local_cluster_ratio：0.60
- boundary_confidence_threshold：0.20
- 随机种子：1110
- 旧实验结果：未修改；本实验使用独立结果根目录

## 完成情况

- 期望被试数：{len(expected)}
- 完成被试数：{len(subject_rows)}
- 失败被试数：{len(failures)}
- 缺失被试数：{len(missing)}

## K=40聚类指标

| 指标 | 均值 | 中位数 | 被试级bootstrap 95% CI |
|---|---:|---:|---:|
{chr(10).join(metric_lines)}

## 运行资源

- 总CPU时间：{aggregate['runtime']['total_cpu_hours'] if len(runtimes) else 'NA'} 小时
- 平均每名被试：{aggregate['runtime']['mean_seconds'] if len(runtimes) else 'NA'} 秒
- 最大峰值内存：{aggregate['memory']['max_peak_mb'] if len(memories) else 'NA'} MB

完整逐被试、bundle、内部阶段和运行时间数据见本目录中的CSV文件。
"""
    (SUMMARY_ROOT / "final_report.md").write_text(report, encoding="utf-8")

    code_hashes = {}
    for name in ("config.py", "run_qb_hardidk_agglo.py", "common.py", "reference/run_subject_1148_qb_hardidk_agglo.py"):
        path = RUN_ROOT / "code" / name
        code_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "name": "qb8_hr020_nc3_lcr060_bct020_K40_w5_20260717",
        "run_root": str(RUN_ROOT),
        "result_root": str(RESULT_ROOT),
        "subject_set": "common_test",
        "subject_count": len(expected),
        "workers": 5,
        "K_VALUES": K_VALUES,
        "parameters": QB_HARDIDK,
        "code_sha256": code_hashes,
        "old_result_root": "/data/hxl/QB_HardIDK_83/results (read-only source for manifests only)",
    }
    (RUN_ROOT / "experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
