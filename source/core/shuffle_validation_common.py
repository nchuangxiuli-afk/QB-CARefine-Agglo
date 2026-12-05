from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def force_single_thread() -> None:
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(value.shape).encode("ascii"))
    digest.update(value.view(np.uint8))
    return digest.hexdigest()


def config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_reference(path: Path, module_name: str):
    project_root = str(path.parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import pinned reference: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def read_subjects(path: Path) -> list[str]:
    subjects = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(subjects) != 81 or len(set(subjects)) != 81:
        raise ValueError(f"Expected exactly 81 unique common-test subjects, found {len(subjects)}")
    forbidden = {"sub-1113", "sub-1148"}.intersection(subjects)
    if forbidden:
        raise ValueError(f"Excluded subjects unexpectedly present: {sorted(forbidden)}")
    return subjects


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def direct_recobundles_evaluation(
    true_labels: np.ndarray,
    predicted: np.ndarray,
    class_names: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate named RecoBundles labels directly; -1 is the unrecognized class."""
    true_labels = np.asarray(true_labels, dtype=np.int32)
    predicted = np.asarray(predicted, dtype=np.int32)
    if len(true_labels) != len(predicted):
        raise ValueError("Ground-truth and predicted label lengths differ")
    per_bundle: list[dict[str, Any]] = []
    precision_values: list[float] = []
    recall_values: list[float] = []
    dice_values: list[float] = []
    jaccard_values: list[float] = []
    for class_id, class_name in enumerate(class_names):
        truth = true_labels == class_id
        estimate = predicted == class_id
        intersection = int(np.count_nonzero(truth & estimate))
        cluster_size = int(estimate.sum())
        bundle_size = int(truth.sum())
        precision = intersection / cluster_size if cluster_size else 0.0
        recall = intersection / bundle_size if bundle_size else 0.0
        dice = 2 * intersection / (cluster_size + bundle_size) if cluster_size + bundle_size else 0.0
        union = cluster_size + bundle_size - intersection
        jaccard = intersection / union if union else 0.0
        precision_values.append(precision)
        recall_values.append(recall)
        dice_values.append(dice)
        jaccard_values.append(jaccard)
        per_bundle.append(
            {
                "bundle_id": int(class_id),
                "bundle_name": str(class_name),
                "recognized_label": int(class_id),
                "intersection": intersection,
                "recognized_count": cluster_size,
                "bundle_size": bundle_size,
                "precision": precision,
                "recall": recall,
                "dice": dice,
                "jaccard": jaccard,
            }
        )
    purity_total = 0
    for predicted_id in np.unique(predicted):
        selected = predicted == predicted_id
        counts = np.bincount(true_labels[selected], minlength=len(class_names))
        purity_total += int(counts.max(initial=0))
    metrics = {
        "dice": float(np.mean(dice_values)),
        "f1": float(np.mean(dice_values)),
        "ari": float(adjusted_rand_score(true_labels, predicted)),
        "nmi": float(normalized_mutual_info_score(true_labels, predicted)),
        "purity": float(purity_total / len(true_labels)),
        "precision": float(np.mean(precision_values)),
        "recall": float(np.mean(recall_values)),
        "jaccard": float(np.mean(jaccard_values)),
        "predicted_cluster_count_including_unrecognized": int(len(np.unique(predicted))),
        "true_bundle_count": int(len(class_names)),
        "unrecognized_count": int(np.count_nonzero(predicted < 0)),
        "unrecognized_ratio": float(np.mean(predicted < 0)),
    }
    return metrics, per_bundle
