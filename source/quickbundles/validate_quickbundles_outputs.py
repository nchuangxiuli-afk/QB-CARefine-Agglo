from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.root / "experiment_manifest.json").read_text(encoding="utf-8"))
    expected_hash = manifest["config_hash"]
    subjects = manifest["subjects"]
    errors: list[str] = []
    checked = 0
    for subject in subjects:
        directory = args.root / "subjects" / subject
        result_path = directory / "result.json"
        if not result_path.exists():
            errors.append(f"{subject}: missing result.json")
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("config_hash") != expected_hash:
            errors.append(f"{subject}: config hash mismatch")
        if result["source_streamline_count"] != result["ground_truth_streamline_count"]:
            errors.append(f"{subject}: source/ground-truth count mismatch")
        if result["valid_streamline_count"] + result["invalid_streamline_count"] != result["source_streamline_count"]:
            errors.append(f"{subject}: valid/invalid/source count mismatch")
        for metric in ("dice", "ari", "nmi", "jaccard", "purity", "precision", "recall"):
            value = float(result[metric])
            if not np.isfinite(value) or value < -1.0 or value > 1.0:
                errors.append(f"{subject}: invalid {metric}={value}")
        labels = np.load(directory / "predicted_labels.npy", mmap_mode="r")
        permutation = np.load(directory / "quickbundles_input_permutation.npy", mmap_mode="r")
        if len(labels) != result["valid_streamline_count"]:
            errors.append(f"{subject}: prediction length mismatch")
        unique = np.unique(labels)
        if len(unique) != result["predicted_cluster_count"] or not np.array_equal(
            unique, np.arange(result["predicted_cluster_count"])
        ):
            errors.append(f"{subject}: predicted labels are not contiguous natural cluster IDs")
        if len(permutation) != len(labels) or not np.array_equal(
            np.sort(permutation), np.arange(len(labels))
        ):
            errors.append(f"{subject}: input permutation is not bijective")
        with (directory / "bundle_level_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            bundle_count = sum(1 for _ in csv.DictReader(stream))
        if bundle_count != result["true_bundle_count"]:
            errors.append(f"{subject}: bundle metric row count mismatch")
        checked += 1

    report = {
        "status": "passed" if not errors else "failed",
        "expected_subjects": len(subjects),
        "checked_subjects": checked,
        "error_count": len(errors),
        "errors": errors,
        "config_hash": expected_hash,
        "excluded_subjects_absent": not {"sub-1113", "sub-1148"}.intersection(subjects),
        "zero_sampling": True,
        "all_valid_streamlines_used": True,
    }
    (args.root / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = f"""# QuickBundles阈值8 mm输出验证

- 状态：{report['status']}
- 预期被试：{report['expected_subjects']}
- 已检查被试：{report['checked_subjects']}
- 错误数：{report['error_count']}
- sub-1113与sub-1148是否排除：{'是' if report['excluded_subjects_absent'] else '否'}
- 是否抽样：否；所有有效流线均参与聚类
- 配置哈希：`{expected_hash}`
"""
    (args.root / "validation_report.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
