from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_DATA_ROOT = Path("/data/hxl/full_brain_83")
DEFAULT_SUBJECT_LIST = Path(
    "/data/hxl/QB_HardIDK_83_runs/"
    "qb8_hr020_nc3_lcr060_bct020_K40_w5_20260717/results/common_test_subjects.txt"
)
DEFAULT_REFERENCE = Path(
    "/data/hxl/QB_HardIDK_83_runs/pureminikmeans_vs_alggo_12_K40_20260731/"
    "reference/run_subject_1148_qb_hardidk_agglo.py"
)
DEFAULT_OUTPUT = Path(
    "/data/hxl/QB_HardIDK_83_runs/quickbundles_thr8_81_20260731"
)

THRESHOLD_MM = float(os.environ.get("QB_THRESHOLD_MM", "8.0"))

CONFIG: dict[str, Any] = {
    "method": "QuickBundles",
    "metric": "MDF_12points",
    "threshold_mm": THRESHOLD_MM,
    "resample_points": 32,
    "canonicalize_direction": True,
    "shuffle_input": True,
    "random_state": 1110,
    "matching_objective": "maximum_raw_streamline_intersection",
    "runtime_definition": (
        "QuickBundles input permutation, clustering, member mapping and label construction; "
        "excludes data loading, preprocessing, evaluation and serialization"
    ),
    "memory_definition": "maximum process RSS observed at explicit stage checkpoints",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_hash() -> str:
    payload = json.dumps(CONFIG, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_reference(path: Path):
    name = "quickbundles_thr8_pinned_reference"
    project_root = str(path.parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import pinned reference: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_one(
    subject_id: str,
    data_root_text: str,
    output_root_text: str,
    reference_text: str,
    overwrite: bool,
) -> dict[str, Any]:
    data_root = Path(data_root_text)
    output_root = Path(output_root_text)
    reference_path = Path(reference_text)
    subject_dir = output_root / "subjects" / subject_id
    completed_path = subject_dir / "completed.json"
    failed_path = subject_dir / "failed.json"
    expected_hash = config_hash()
    if completed_path.exists() and not overwrite:
        existing = json.loads(completed_path.read_text(encoding="utf-8"))
        if existing.get("config_hash") != expected_hash:
            raise RuntimeError(f"{subject_id}: completed output has a different config hash")
        return {"subject_id": subject_id, "status": "skipped", **existing}

    subject_dir.mkdir(parents=True, exist_ok=True)
    ref = load_reference(reference_path)
    memory = ref.MemoryTracker()
    wall_started = time.perf_counter()
    whole_brain_path = data_root / f"{subject_id}__full_brain.trk"
    labels_path = data_root / "labels" / f"{subject_id}__labels.npz"
    try:
        if not whole_brain_path.exists() or not labels_path.exists():
            raise FileNotFoundError(f"Missing input for {subject_id}")
        header = ref.read_trk_header(whole_brain_path)
        source_count = int(header["count"])

        raw_streamlines, loading_time = ref.load_subject_streamlines(whole_brain_path)
        rss_after_loading = memory.checkpoint("after_loading")
        streamlines, original_indices, invalid_indices, preprocessing_time = ref.preprocess_streamlines(
            raw_streamlines, int(CONFIG["resample_points"])
        )
        del raw_streamlines
        gc.collect()
        rss_after_preprocessing = memory.checkpoint("after_preprocessing")

        clusters, _, predicted, permutation, algorithm_time = ref.run_quickbundles_microclustering(
            streamlines=streamlines,
            threshold=float(CONFIG["threshold_mm"]),
            random_state=int(CONFIG["random_state"]),
            metric_name=str(CONFIG["metric"]),
        )
        rss_after_quickbundles = memory.checkpoint("after_quickbundles")
        if len(predicted) != len(streamlines) or np.any(predicted < 0):
            raise AssertionError("QuickBundles did not assign every valid streamline")
        if not np.array_equal(np.sort(permutation), np.arange(len(streamlines))):
            raise AssertionError("QuickBundles input permutation is not bijective")

        true_labels, class_names, ground_truth_total = ref.load_subject_ground_truth(
            labels_path, original_indices
        )
        evaluation_started = time.perf_counter()
        (
            metrics,
            per_bundle,
            dice_matrix_rows,
            cluster_best_rows,
            bundle_best_rows,
            unmatched_rows,
            fragmentation_rows,
            mixing_rows,
        ) = ref.evaluate_final_clustering(true_labels, predicted, class_names)
        evaluation_time = time.perf_counter() - evaluation_started

        np.save(subject_dir / "predicted_labels.npy", predicted.astype(np.int32))
        np.save(subject_dir / "quickbundles_input_permutation.npy", permutation.astype(np.int64))
        np.save(subject_dir / "invalid_streamline_indices.npy", invalid_indices.astype(np.int64))
        full_labels = np.full(source_count, -1, dtype=np.int32)
        full_labels[original_indices] = predicted
        np.save(subject_dir / "predicted_labels_full_order.npy", full_labels)

        write_csv(subject_dir / "bundle_level_metrics.csv", per_bundle)
        write_csv(subject_dir / "cluster_bundle_dice_matrix.csv", dice_matrix_rows)
        write_csv(subject_dir / "cluster_best_bundle_similarity.csv", cluster_best_rows)
        write_csv(subject_dir / "bundle_best_cluster_similarity.csv", bundle_best_rows)
        write_csv(subject_dir / "unmatched_predicted_clusters.csv", unmatched_rows)
        write_csv(subject_dir / "bundle_fragmentation_statistics.csv", fragmentation_rows)
        write_csv(subject_dir / "predicted_cluster_mixing_statistics.csv", mixing_rows)

        result = {
            "subject_id": subject_id,
            "method": "QuickBundles",
            "metric": CONFIG["metric"],
            "threshold_mm": CONFIG["threshold_mm"],
            "resample_points": CONFIG["resample_points"],
            "random_state": CONFIG["random_state"],
            "config_hash": expected_hash,
            "source_streamline_count": source_count,
            "valid_streamline_count": int(len(streamlines)),
            "invalid_streamline_count": int(len(invalid_indices)),
            "ground_truth_streamline_count": int(ground_truth_total),
            "true_bundle_count": int(len(class_names)),
            "predicted_cluster_count": int(len(clusters)),
            **metrics,
            "algorithm_time_seconds": float(algorithm_time),
            "data_loading_time_seconds": float(loading_time),
            "preprocessing_time_seconds": float(preprocessing_time),
            "evaluation_time_seconds": float(evaluation_time),
            "wall_time_seconds": float(time.perf_counter() - wall_started),
            "rss_mb_after_loading": float(rss_after_loading),
            "rss_mb_after_preprocessing": float(rss_after_preprocessing),
            "rss_mb_after_quickbundles": float(rss_after_quickbundles),
            "peak_memory_mb": float(memory.peak_mb),
            "unmatched_predicted_cluster_count": int(len(unmatched_rows)),
            "unmatched_predicted_streamline_count": int(
                sum(int(row["cluster_size"]) for row in unmatched_rows)
            ),
        }
        (subject_dir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_csv(subject_dir / "subject_metrics.csv", [result])
        completed = {
            "status": "completed",
            "subject_id": subject_id,
            "config_hash": expected_hash,
            "algorithm_time_seconds": result["algorithm_time_seconds"],
            "dice": result["dice"],
            "predicted_cluster_count": result["predicted_cluster_count"],
        }
        completed_path.write_text(json.dumps(completed, indent=2), encoding="utf-8")
        if failed_path.exists():
            failed_path.unlink()
        return completed
    except Exception as error:
        failure = {
            "status": "failed",
            "subject_id": subject_id,
            "config_hash": expected_hash,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        failed_path.write_text(json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8")
        return failure


def read_subjects(path: Path) -> list[str]:
    subjects = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(subjects) != 81 or len(set(subjects)) != 81:
        raise ValueError(f"Expected exactly 81 unique common-test subjects, found {len(subjects)}")
    forbidden = {"sub-1113", "sub-1148"}.intersection(subjects)
    if forbidden:
        raise ValueError(f"Excluded subjects unexpectedly present: {sorted(forbidden)}")
    return subjects


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--subject-list", type=Path, default=DEFAULT_SUBJECT_LIST)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--subject", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    subjects = read_subjects(args.subject_list)
    if args.subject:
        requested = set(args.subject)
        unknown = sorted(requested.difference(subjects))
        if unknown:
            raise ValueError(f"Requested subjects are not in common_test: {unknown}")
        subjects = [subject for subject in subjects if subject in requested]

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": f"QuickBundles_MDF12_threshold{CONFIG['threshold_mm']:g}_common81",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "subjects": subjects,
        "subject_count": len(subjects),
        "excluded_subjects": ["sub-1113", "sub-1148"],
        "data_root": str(args.data_root),
        "subject_list": str(args.subject_list),
        "reference_source": str(args.reference),
        "reference_sha256": sha256_file(args.reference),
        "runner_sha256": sha256_file(Path(__file__)),
        "workers": int(args.workers),
        "thread_limits": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"
        )},
        "config": CONFIG,
        "config_hash": config_hash(),
    }
    (args.output_root / "experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_root / "common_test_subjects.txt").write_text(
        "\n".join(subjects) + "\n", encoding="utf-8"
    )

    workers = max(1, min(int(args.workers), len(subjects)))
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                run_one,
                subject,
                str(args.data_root),
                str(args.output_root),
                str(args.reference),
                bool(args.overwrite),
            ): subject
            for subject in subjects
        }
        for future in as_completed(futures):
            subject = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {"subject_id": subject, "status": "failed", "error": str(error)}
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)

    status_counts: dict[str, int] = {}
    for result in results:
        status = str(result.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
    run_status = {
        "subject_count": len(subjects),
        "status_counts": status_counts,
        "completed_result_files": len(list((args.output_root / "subjects").glob("*/result.json"))),
        "failed_files": len(list((args.output_root / "subjects").glob("*/failed.json"))),
    }
    (args.output_root / "run_status.json").write_text(
        json.dumps(run_status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(run_status, ensure_ascii=False, indent=2), flush=True)
    if run_status["failed_files"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
