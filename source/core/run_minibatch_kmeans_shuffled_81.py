from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import gc
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from shuffle_validation_common import (
    THREAD_VARIABLES,
    config_hash,
    load_reference,
    read_subjects,
    sha256_array,
    sha256_file,
    write_csv,
    write_json,
)


DEFAULT_DATA_ROOT = Path("/data/hxl/full_brain_83")
DEFAULT_SUBJECT_LIST = Path(__file__).resolve().parent / "common_test_subjects.txt"
DEFAULT_REFERENCE = Path(__file__).resolve().parent / "reference" / "run_subject_1148_qb_hardidk_agglo.py"
DEFAULT_OUTPUT = Path(
    "/data/hxl/QB_HardIDK_83_runs/shuffled_input_validation_81_20260801/"
    "outputs/minibatch_kmeans_shuffled"
)

CONFIG: dict[str, Any] = {
    "method": "MiniBatchKMeans",
    "k": 40,
    "resample_points": 32,
    "feature_dimension": 96,
    "canonicalize_direction": True,
    "shuffle_input": True,
    "shuffle_random_state": 1110,
    "minibatch_random_state": 1110,
    "n_init": 10,
    "batch_size": 4096,
    "matching_objective": "maximum_raw_streamline_intersection",
    "prediction_storage_order": "valid original streamline order",
    "runtime_definition": (
        "input permutation, feature indexing and MiniBatchKMeans fit_predict; "
        "excludes data loading, 32-point preprocessing, evaluation and serialization"
    ),
}


def run_one(subject_id: str, data_root_text: str, output_root_text: str,
            reference_text: str, overwrite: bool) -> dict[str, Any]:
    data_root = Path(data_root_text)
    output_root = Path(output_root_text)
    reference_path = Path(reference_text)
    subject_dir = output_root / "subjects" / subject_id
    completed_path = subject_dir / "completed.json"
    failed_path = subject_dir / "failed.json"
    expected_hash = config_hash(CONFIG)
    if completed_path.exists() and not overwrite:
        existing = json.loads(completed_path.read_text(encoding="utf-8"))
        if existing.get("config_hash") != expected_hash:
            raise RuntimeError(f"{subject_id}: completed output has a different config hash")
        return {"subject_id": subject_id, "status": "skipped", **existing}

    subject_dir.mkdir(parents=True, exist_ok=True)
    ref = load_reference(reference_path, f"mbk_shuffled_reference_{subject_id.replace('-', '_')}")
    memory = ref.MemoryTracker()
    wall_started = time.perf_counter()
    whole_brain_path = data_root / f"{subject_id}__full_brain.trk"
    labels_path = data_root / "labels" / f"{subject_id}__labels.npz"
    try:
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

        algorithm_started = time.perf_counter()
        rng = np.random.default_rng(int(CONFIG["shuffle_random_state"]))
        permutation = rng.permutation(len(streamlines)).astype(np.int64)
        if np.array_equal(permutation, np.arange(len(streamlines))):
            raise AssertionError("Input order was not changed")
        if not np.array_equal(np.sort(permutation), np.arange(len(streamlines))):
            raise AssertionError("Input permutation is not bijective")
        features_shuffled = np.ascontiguousarray(streamlines[permutation].reshape(len(streamlines), -1))
        predicted_shuffled = MiniBatchKMeans(
            n_clusters=int(CONFIG["k"]),
            random_state=int(CONFIG["minibatch_random_state"]),
            n_init=int(CONFIG["n_init"]),
            batch_size=min(int(CONFIG["batch_size"]), len(streamlines)),
        ).fit_predict(features_shuffled).astype(np.int32)
        predicted = np.empty_like(predicted_shuffled)
        predicted[permutation] = predicted_shuffled
        algorithm_time = time.perf_counter() - algorithm_started
        rss_after_algorithm = memory.checkpoint("after_minibatch_kmeans")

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

        np.save(subject_dir / "input_permutation.npy", permutation)
        np.save(subject_dir / "predicted_labels_shuffled_order.npy", predicted_shuffled)
        np.save(subject_dir / "predicted_labels_valid_original_order.npy", predicted)
        np.save(subject_dir / "valid_original_indices.npy", original_indices.astype(np.int64))
        np.save(subject_dir / "invalid_streamline_indices.npy", invalid_indices.astype(np.int64))
        full_labels = np.full(source_count, -1, dtype=np.int32)
        full_labels[original_indices] = predicted
        np.save(subject_dir / "predicted_labels_full_original_order.npy", full_labels)
        write_csv(subject_dir / "bundle_level_metrics.csv", per_bundle)
        write_csv(subject_dir / "cluster_bundle_dice_matrix.csv", dice_matrix_rows)
        write_csv(subject_dir / "cluster_best_bundle_similarity.csv", cluster_best_rows)
        write_csv(subject_dir / "bundle_best_cluster_similarity.csv", bundle_best_rows)
        write_csv(subject_dir / "unmatched_predicted_clusters.csv", unmatched_rows)
        write_csv(subject_dir / "bundle_fragmentation_statistics.csv", fragmentation_rows)
        write_csv(subject_dir / "predicted_cluster_mixing_statistics.csv", mixing_rows)

        result = {
            "subject_id": subject_id,
            **CONFIG,
            "config_hash": expected_hash,
            "input_permutation_sha256": sha256_array(permutation),
            "source_streamline_count": source_count,
            "valid_streamline_count": int(len(streamlines)),
            "invalid_streamline_count": int(len(invalid_indices)),
            "ground_truth_streamline_count": int(ground_truth_total),
            **metrics,
            "algorithm_time_seconds": float(algorithm_time),
            "data_loading_time_seconds": float(loading_time),
            "preprocessing_time_seconds": float(preprocessing_time),
            "evaluation_time_seconds": float(evaluation_time),
            "wall_time_seconds": float(time.perf_counter() - wall_started),
            "rss_mb_after_loading": float(rss_after_loading),
            "rss_mb_after_preprocessing": float(rss_after_preprocessing),
            "rss_mb_after_algorithm": float(rss_after_algorithm),
            "peak_memory_mb": float(memory.peak_mb),
        }
        write_json(subject_dir / "result.json", result)
        write_csv(subject_dir / "subject_metrics.csv", [result])
        completed = {
            "status": "completed",
            "subject_id": subject_id,
            "config_hash": expected_hash,
            "dice": result["dice"],
            "algorithm_time_seconds": result["algorithm_time_seconds"],
        }
        write_json(completed_path, completed)
        failed_path.unlink(missing_ok=True)
        return completed
    except Exception as error:
        failure = {
            "status": "failed",
            "subject_id": subject_id,
            "config_hash": expected_hash,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        write_json(failed_path, failure)
        return failure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--subject-list", type=Path, default=DEFAULT_SUBJECT_LIST)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--subject", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    subjects = read_subjects(args.subject_list)
    if args.subject:
        requested = set(args.subject)
        subjects = [subject for subject in subjects if subject in requested]
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_root / "experiment_manifest.json",
        {
            "experiment": "MiniBatchKMeans_K40_shuffled_input_common81",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "subjects": subjects,
            "subject_count": len(subjects),
            "excluded_subjects": ["sub-1113", "sub-1148"],
            "reference_source": str(args.reference),
            "reference_sha256": sha256_file(args.reference),
            "runner_sha256": sha256_file(Path(__file__)),
            "workers": int(args.workers),
            "thread_limits": {name: os.environ.get(name) for name in THREAD_VARIABLES},
            "config": CONFIG,
            "config_hash": config_hash(CONFIG),
        },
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
            result = future.result()
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    write_json(args.output_root / "run_status.json", results)
    failures = [row for row in results if row.get("status") == "failed"]
    if failures:
        raise SystemExit(f"{len(failures)} subject(s) failed")


if __name__ == "__main__":
    main()
