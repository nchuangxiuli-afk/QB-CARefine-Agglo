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
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from dipy.align.streamlinear import whole_brain_slr
from dipy.segment.bundles import RecoBundles
from dipy.segment.clustering import QuickBundles
from dipy.tracking.distances import bundles_distances_mdf
from dipy.tracking.streamline import set_number_of_points, transform_streamlines
from nibabel.streamlines.array_sequence import ArraySequence

from shuffle_validation_common import (
    THREAD_VARIABLES,
    config_hash,
    direct_recobundles_evaluation,
    load_reference,
    read_subjects,
    sha256_array,
    sha256_file,
    write_csv,
    write_json,
)


DEFAULT_DATA_ROOT = Path("/data/hxl/full_brain_83")
DEFAULT_SUBJECT_LIST = Path(__file__).resolve().parent / "common_test_subjects.txt"
DEFAULT_REFERENCE_CODE = Path(__file__).resolve().parent / "reference" / "run_subject_1148_qb_hardidk_agglo.py"
DEFAULT_OUTPUT = Path(
    "/data/hxl/QB_HardIDK_83_runs/shuffled_input_validation_81_20260801/"
    "outputs/recobundles_shuffled"
)
REFERENCE_SUBJECT = "sub-1113"

CONFIG: dict[str, Any] = {
    "method": "RecoBundles",
    "task": "template-driven known-bundle recognition reference",
    "reference_subject": REFERENCE_SUBJECT,
    "shuffle_input": True,
    "shuffle_random_state": 1110,
    "random_state": 1110,
    "model_clust_thr": 2.5,
    "reduction_thr": 15.0,
    "pruning_thr": 8.0,
    "slr": False,
    "global_slr": True,
    "slr_select_random": 2000,
    "cluster_threshold": 25.0,
    "nb_points": 20,
    "greater_than": 0.0,
    "less_than": 1000000.0,
    "num_threads": 4,
    "unrecognized_label": -1,
    "overlap_resolution": "assign each streamline to the recognized bundle with minimum MDF to model centroids",
    "evaluation": "named bundle labels evaluated directly; unrecognized streamlines remain an extra -1 class",
    "prediction_storage_order": "full original streamline order",
    "runtime_definition": "end-to-end wall time including model load, target load, SLR and recognition",
}


def load_labels(labels_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(labels_path, allow_pickle=False) as labels:
        names = labels["class_names"].astype(str)
        counts = labels["counts"].astype(np.int64)
    return np.repeat(np.arange(len(names), dtype=np.int32), counts), names


def model_centroids(bundle: ArraySequence, threshold: float, points: int) -> ArraySequence:
    clusters = QuickBundles(threshold=threshold, metric="MDF_12points").cluster(bundle)
    return ArraySequence([set_number_of_points(item, points) for item in clusters.centroids])


def load_reference_models(data_root: Path, cache_root: Path, ref) -> tuple[np.ndarray, list[ArraySequence], ArraySequence]:
    labels_path = data_root / "labels" / f"{REFERENCE_SUBJECT}__labels.npz"
    _, names = load_labels(labels_path)
    with np.load(labels_path, allow_pickle=False) as labels:
        counts = labels["counts"].astype(np.int64)
    reference_streams = ArraySequence(ref.iter_trk(data_root / f"{REFERENCE_SUBJECT}__full_brain.trk"))
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"reference_models_{REFERENCE_SUBJECT}_thr2p5.npz"
    if cache_path.exists():
        with np.load(cache_path) as stored:
            models = [ArraySequence(stored[f"bundle_{index}"]) for index in range(len(names))]
        return names, models, reference_streams
    models: list[ArraySequence] = []
    start = 0
    for count in counts:
        bundle = ArraySequence(reference_streams[start:start + int(count)])
        start += int(count)
        models.append(model_centroids(bundle, float(CONFIG["model_clust_thr"]), int(CONFIG["nb_points"])))
    temporary = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            **{f"bundle_{index}": np.asarray(bundle) for index, bundle in enumerate(models)},
        )
    if not cache_path.exists():
        temporary.replace(cache_path)
    else:
        temporary.unlink(missing_ok=True)
    return names, models, reference_streams


def run_one(subject_id: str, data_root_text: str, output_root_text: str,
            reference_code_text: str, overwrite: bool) -> dict[str, Any]:
    data_root = Path(data_root_text)
    output_root = Path(output_root_text)
    reference_code = Path(reference_code_text)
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
    ref = load_reference(reference_code, f"reco_shuffled_reference_{subject_id.replace('-', '_')}")
    memory = ref.MemoryTracker()
    wall_started = time.perf_counter()
    try:
        reference_names, models, reference_streams = load_reference_models(
            data_root, output_root / "cache", ref
        )
        rss_after_reference = memory.checkpoint("after_reference")
        target_original = ArraySequence(ref.iter_trk(data_root / f"{subject_id}__full_brain.trk"))
        true_labels, target_names = load_labels(data_root / "labels" / f"{subject_id}__labels.npz")
        if len(target_original) != len(true_labels):
            raise ValueError("Target tractogram and label lengths differ")
        rng = np.random.default_rng(int(CONFIG["shuffle_random_state"]))
        permutation = rng.permutation(len(target_original)).astype(np.int64)
        if np.array_equal(permutation, np.arange(len(target_original))):
            raise AssertionError("Input order was not changed")
        if not np.array_equal(np.sort(permutation), np.arange(len(target_original))):
            raise AssertionError("Input permutation is not bijective")
        target = ArraySequence([target_original[int(index)] for index in permutation])
        del target_original
        gc.collect()
        rss_after_target = memory.checkpoint("after_shuffled_target")

        algorithm_started = time.perf_counter()
        if bool(CONFIG["global_slr"]):
            target, slr_matrix, _, _ = whole_brain_slr(
                reference_streams,
                target,
                x0="affine",
                verbose=False,
                select_random=int(CONFIG["slr_select_random"]),
                rng=np.random.default_rng(int(CONFIG["random_state"])),
            )
            np.save(subject_dir / "global_slr_affine.npy", slr_matrix)
        recognizer = RecoBundles(
            target,
            greater_than=float(CONFIG["greater_than"]),
            less_than=float(CONFIG["less_than"]),
            clust_thr=float(CONFIG["cluster_threshold"]),
            nb_pts=int(CONFIG["nb_points"]),
            rng=np.random.default_rng(int(CONFIG["random_state"])),
            verbose=False,
        )
        predicted_shuffled = np.full(len(target), int(CONFIG["unrecognized_label"]), dtype=np.int32)
        best_distance = np.full(len(target), np.inf, dtype=np.float32)
        target_name_to_id = {str(name): index for index, name in enumerate(target_names)}
        recognized_rows: list[dict[str, Any]] = []
        for reference_class_id, (reference_name, model) in enumerate(zip(reference_names, models)):
            reference_name = str(reference_name)
            target_class_id = target_name_to_id.get(reference_name)
            if target_class_id is None or not len(model):
                recognized_rows.append(
                    {"bundle_name": reference_name, "status": "not_in_target", "recognized": 0}
                )
                continue
            _, indices = recognizer.recognize(
                model,
                float(CONFIG["model_clust_thr"]),
                reduction_thr=float(CONFIG["reduction_thr"]),
                slr=bool(CONFIG["slr"]),
                num_threads=int(CONFIG["num_threads"]),
                pruning_thr=float(CONFIG["pruning_thr"]),
            )
            indices = np.asarray(indices, dtype=np.int64)
            selected_count = 0
            if len(indices):
                representatives = model_centroids(
                    model, float(CONFIG["model_clust_thr"]), int(CONFIG["nb_points"])
                )
                found = ArraySequence(
                    [set_number_of_points(target[int(index)], int(CONFIG["nb_points"])) for index in indices]
                )
                distances = np.empty(len(found), dtype=np.float32)
                for start in range(0, len(found), 4096):
                    stop = min(start + 4096, len(found))
                    distances[start:stop] = bundles_distances_mdf(found[start:stop], representatives).min(axis=1)
                improved = distances < best_distance[indices]
                selected = indices[improved]
                predicted_shuffled[selected] = int(target_class_id)
                best_distance[selected] = distances[improved]
                selected_count = int(len(selected))
            recognized_rows.append(
                {
                    "reference_bundle_id": int(reference_class_id),
                    "target_bundle_id": int(target_class_id),
                    "bundle_name": reference_name,
                    "status": "processed",
                    "recognized_candidates": int(len(indices)),
                    "selected_after_overlap_resolution": selected_count,
                }
            )
            write_json(
                subject_dir / "progress.json",
                {
                    "completed_reference_bundles": int(reference_class_id + 1),
                    "total_reference_bundles": int(len(models)),
                    "last_bundle": reference_name,
                    "recognized_so_far": int(np.count_nonzero(predicted_shuffled >= 0)),
                },
            )
        algorithm_time = time.perf_counter() - algorithm_started
        rss_after_algorithm = memory.checkpoint("after_recobundles")

        predicted = np.empty_like(predicted_shuffled)
        predicted[permutation] = predicted_shuffled
        recognition_distance = np.empty_like(best_distance)
        recognition_distance[permutation] = best_distance
        metrics, per_bundle = direct_recobundles_evaluation(true_labels, predicted, target_names)

        np.save(subject_dir / "input_permutation.npy", permutation)
        np.save(subject_dir / "predicted_labels_shuffled_order.npy", predicted_shuffled)
        np.save(subject_dir / "predicted_labels_full_original_order.npy", predicted)
        np.save(subject_dir / "recognition_distance_full_original_order.npy", recognition_distance)
        write_csv(subject_dir / "bundle_level_metrics.csv", per_bundle)
        write_csv(subject_dir / "recognition_summary.csv", recognized_rows)
        result = {
            "subject_id": subject_id,
            **CONFIG,
            "config_hash": expected_hash,
            "input_permutation_sha256": sha256_array(permutation),
            "source_streamline_count": int(len(true_labels)),
            **metrics,
            "algorithm_time_seconds": float(algorithm_time),
            "wall_time_seconds": float(time.perf_counter() - wall_started),
            "rss_mb_after_reference": float(rss_after_reference),
            "rss_mb_after_target": float(rss_after_target),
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
            "unrecognized_ratio": result["unrecognized_ratio"],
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
    parser.add_argument("--reference-code", type=Path, default=DEFAULT_REFERENCE_CODE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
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
            "experiment": "RecoBundles_fixed_sub1113_shuffled_input_common81",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "subjects": subjects,
            "subject_count": len(subjects),
            "excluded_subjects": ["sub-1113", "sub-1148"],
            "reference_code": str(args.reference_code),
            "reference_code_sha256": sha256_file(args.reference_code),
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
                str(args.reference_code),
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
