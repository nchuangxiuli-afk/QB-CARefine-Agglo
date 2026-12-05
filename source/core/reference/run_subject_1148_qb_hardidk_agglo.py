from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import dipy
import numpy as np
import scipy
import sklearn
from dipy.segment.clustering import QuickBundles
from dipy.tracking.streamline import set_number_of_points
from nibabel.streamlines.array_sequence import ArraySequence
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import iter_trk, read_trk_header  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


METHOD_NAME = "QB_HardIDK_MBK_Agglo_K36"
EPS = 1e-8
COMPLEXITY_NAMES = (
    "length_cv",
    "curvature",
    "endpoint_dispersion",
    "spatial_dispersion",
    "direction_variation",
)


@dataclass
class Microcluster:
    microcluster_id: int
    members: np.ndarray
    centroid: np.ndarray
    medoid_index: int
    size: int
    mean_length: float
    std_length: float
    length_cv: float
    curvature: float
    endpoint_dispersion: float
    spatial_dispersion: float
    direction_variation: float
    radius: float
    radius_sampled: bool
    start_centroid: np.ndarray
    end_centroid: np.ndarray
    mean_direction: np.ndarray
    complexity_score: float = 0.0
    ambiguity_score: float = 0.0
    raw_ambiguity: float = 0.0
    difficulty_score: float = 0.0
    standardized: dict[str, float] = field(default_factory=dict)
    neighbor_ids: list[int] = field(default_factory=list)
    nearest_mdf: float = math.nan
    minimum_endpoint_distance: float = math.nan
    difficulty_rank: int = -1
    is_hard_core: bool = False
    is_hard_neighbor: bool = False
    region_id: int | None = None


@dataclass
class HardRegion:
    region_id: int
    core_ids: list[int]
    neighbor_ids: list[int]
    microcluster_ids: list[int]
    members: np.ndarray


@dataclass
class CandidateCluster:
    candidate_id: int
    candidate_type: str
    members: np.ndarray
    source_microcluster_ids: list[int]
    medoid: np.ndarray
    medoid_index: int
    start_centroid: np.ndarray
    end_centroid: np.ndarray
    mean_direction: np.ndarray
    mean_length: float
    radius: float
    region_id: int | None = None
    local_cluster_id: int | None = None
    local_clusterer: str = ""
    complexity_score: float = math.nan
    ambiguity_score: float = math.nan
    difficulty_score: float = math.nan


class MemoryTracker:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.peak_mb = 0.0

    def rss_mb(self) -> float:
        if psutil is None:
            return 0.0
        value = psutil.Process(os.getpid()).memory_info().rss / (1024.0**2)
        self.peak_mb = max(self.peak_mb, value)
        return value

    def checkpoint(self, stage: str) -> float:
        value = self.rss_mb()
        self.rows.append({"stage": stage, "rss_mb": value})
        return value


class FittedIDKMapper:
    """Isolation-distribution feature mapper with a reusable fitted basis."""

    def __init__(self, psi: int, n_iterations: int, random_state: int) -> None:
        self.psi = int(psi)
        self.n_iterations = int(n_iterations)
        self.random_state = int(random_state)
        self.centers_: list[np.ndarray] = []
        self.radii_: list[np.ndarray] = []
        self.trees_: list[BallTree] = []
        self.fit_call_count = 0
        self.transform_call_count = 0
        self.fit_point_count = 0
        self.basis_id = ""
        self.is_fitted = False

    @property
    def feature_dimension(self) -> int:
        return self.psi * self.n_iterations

    def fit(self, points: np.ndarray) -> "FittedIDKMapper":
        points = np.asarray(points, dtype=np.float32)
        if self.fit_call_count:
            raise RuntimeError("An IDK mapper may only be fitted once")
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("IDK fit points must have shape (n, 3) and be finite")
        if len(points) < self.psi:
            raise ValueError(f"IDK psi={self.psi} exceeds fit point count={len(points)}")
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_iterations):
            selected = rng.choice(len(points), self.psi, replace=False)
            centers = np.ascontiguousarray(points[selected], dtype=np.float32)
            tree = BallTree(centers)
            neighbor_distances, _ = tree.query(centers, k=2)
            radii = np.asarray(neighbor_distances[:, 1], dtype=np.float32)
            self.centers_.append(centers)
            self.radii_.append(radii)
            self.trees_.append(tree)
        digest = hashlib.sha256()
        digest.update(np.stack(self.centers_).tobytes())
        digest.update(np.stack(self.radii_).tobytes())
        digest.update(np.arange(0, self.feature_dimension, self.psi, dtype=np.int32).tobytes())
        self.basis_id = digest.hexdigest()
        self.fit_point_count = len(points)
        self.fit_call_count = 1
        self.is_fitted = True
        return self

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("IDK mapper must be fitted before transform")
        points = np.asarray(points, dtype=np.float32)
        result = np.zeros((len(points), self.feature_dimension), dtype=np.float32)
        for iteration, (tree, radii) in enumerate(zip(self.trees_, self.radii_)):
            distance, nearest = tree.query(points, k=1)
            nearest = nearest[:, 0]
            accepted = distance[:, 0] <= radii[nearest]
            rows = np.flatnonzero(accepted)
            result[rows, iteration * self.psi + nearest[rows]] = 1.0
        self.transform_call_count += 1
        return result

    def transform_streamlines(self, streamlines: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("IDK mapper must be fitted before transform")
        streamlines = np.asarray(streamlines, dtype=np.float32)
        if streamlines.ndim != 3 or streamlines.shape[2] != 3:
            raise ValueError("streamlines must have shape (n, points, 3)")
        output = np.empty((len(streamlines), self.feature_dimension), dtype=np.float32)
        for start in range(0, len(streamlines), int(batch_size)):
            stop = min(start + int(batch_size), len(streamlines))
            block = streamlines[start:stop]
            point_features = self.transform_points(block.reshape(-1, 3))
            output[start:stop] = point_features.reshape(len(block), block.shape[1], -1).mean(axis=1)
        return output

    def fit_transform_streamlines(self, streamlines: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        streamlines = np.asarray(streamlines, dtype=np.float32)
        self.fit(streamlines.reshape(-1, 3))
        return self.transform_streamlines(streamlines, batch_size=batch_size)


def setup_logger(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("qb_hardidk_agglo")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(output_dir / "experiment.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(json_ready(value), ensure_ascii=False, indent=2), encoding="utf-8")


def vector_text(values: Sequence[float]) -> str:
    return ";".join(f"{float(value):.8g}" for value in values)


def index_text(values: Sequence[int]) -> str:
    return ";".join(str(int(value)) for value in values)


def robust_scale(values: np.ndarray, axis: int = 0, clip: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    median = np.median(values, axis=axis)
    q25, q75 = np.percentile(values, [25, 75], axis=axis)
    iqr = np.maximum(q75 - q25, EPS)
    scaled = (values - median) / iqr
    if clip:
        scaled = np.clip(scaled, -5.0, 5.0)
    return scaled, np.asarray(median), np.asarray(iqr)


def mdf_to_prototypes(streamlines: np.ndarray, prototypes: np.ndarray, batch_size: int = 512) -> np.ndarray:
    streamlines = np.asarray(streamlines, dtype=np.float32)
    prototypes = np.asarray(prototypes, dtype=np.float32)
    output = np.empty((len(streamlines), len(prototypes)), dtype=np.float32)
    for start in range(0, len(streamlines), int(batch_size)):
        stop = min(start + int(batch_size), len(streamlines))
        block = streamlines[start:stop]
        direct = np.linalg.norm(block[:, None] - prototypes[None], axis=3).mean(axis=2)
        reverse = np.linalg.norm(block[:, None] - prototypes[None, :, ::-1], axis=3).mean(axis=2)
        output[start:stop] = np.minimum(direct, reverse)
    return output


def endpoint_distance(first: Microcluster | CandidateCluster, second: Microcluster | CandidateCluster) -> float:
    direct = (np.linalg.norm(first.start_centroid - second.start_centroid) +
              np.linalg.norm(first.end_centroid - second.end_centroid)) / 2.0
    reverse = (np.linalg.norm(first.start_centroid - second.end_centroid) +
               np.linalg.norm(first.end_centroid - second.start_centroid)) / 2.0
    return float(min(direct, reverse))


def canonical_direction(streamline: np.ndarray) -> np.ndarray:
    streamline = np.asarray(streamline, dtype=np.float32)
    return streamline[::-1].copy() if tuple(streamline[-1]) < tuple(streamline[0]) else streamline


def locate_subject_data(config: dict[str, Any], logger: logging.Logger) -> tuple[Path, Path]:
    whole_brain = Path(config["whole_brain_path"])
    labels = Path(config["ground_truth_path"])
    logger.info("Selected whole-brain path: %s", whole_brain)
    logger.info("Ground truth path reserved for post-clustering evaluation: %s", labels)
    if not whole_brain.exists():
        raise FileNotFoundError(f"Missing sub-1148 whole-brain file: {whole_brain}")
    if not labels.exists():
        raise FileNotFoundError(f"Missing sub-1148 ground-truth file: {labels}")
    return whole_brain, labels


def load_subject_streamlines(path: Path) -> tuple[ArraySequence, float]:
    started = time.perf_counter()
    streamlines = ArraySequence(iter_trk(path))
    return streamlines, time.perf_counter() - started


def preprocess_streamlines(streamlines: ArraySequence, points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    started = time.perf_counter()
    valid: list[np.ndarray] = []
    original_indices: list[int] = []
    invalid_indices: list[int] = []
    for index, streamline in enumerate(streamlines):
        array = np.asarray(streamline, dtype=np.float32)
        if len(array) < 2 or array.shape[1:] != (3,) or not np.isfinite(array).all():
            invalid_indices.append(index)
            continue
        item = set_number_of_points(array, int(points)).astype(np.float32)
        if not np.isfinite(item).all():
            invalid_indices.append(index)
            continue
        valid.append(canonical_direction(item))
        original_indices.append(index)
    result = np.stack(valid).astype(np.float32)
    return (result, np.asarray(original_indices, dtype=np.int64),
            np.asarray(invalid_indices, dtype=np.int64), time.perf_counter() - started)


def run_quickbundles_microclustering(
    streamlines: np.ndarray,
    threshold: float,
    random_state: int,
    metric_name: str = "MDF_12points",
) -> tuple[Any, list[np.ndarray], np.ndarray, np.ndarray, float]:
    """Run QuickBundles on a fixed random permutation and map members back."""
    started = time.perf_counter()
    rng = np.random.default_rng(int(random_state))
    permutation = rng.permutation(len(streamlines))
    shuffled_streamlines = streamlines[permutation]
    clusters = QuickBundles(threshold=float(threshold), metric=metric_name).cluster(shuffled_streamlines)
    labels = np.full(len(streamlines), -1, dtype=np.int32)
    mapped_members: list[np.ndarray] = []
    for cluster_id, cluster in enumerate(clusters):
        shuffled_indices = np.asarray(cluster.indices, dtype=np.int64)
        original_internal_indices = np.asarray(permutation[shuffled_indices], dtype=np.int64)
        mapped_members.append(original_internal_indices)
        labels[original_internal_indices] = cluster_id
    if np.any(labels < 0):
        raise AssertionError("QuickBundles left streamlines unassigned")
    return clusters, mapped_members, labels, permutation, time.perf_counter() - started


def streamline_geometry(cluster: np.ndarray) -> dict[str, Any]:
    cluster = np.asarray(cluster, dtype=np.float32)
    segments = np.diff(cluster, axis=1)
    segment_lengths = np.linalg.norm(segments, axis=2)
    lengths = segment_lengths.sum(axis=1)
    mean_length = float(lengths.mean())
    starts, ends = cluster[:, 0], cluster[:, -1]
    directions = ends - starts
    unit_directions = directions / np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-6)
    mean_direction = unit_directions.mean(axis=0)
    mean_direction_norm = float(np.linalg.norm(mean_direction))
    if len(cluster) < 2:
        curvature = endpoint_dispersion = spatial_dispersion = direction_variation = 0.0
        if mean_direction_norm < 1e-6:
            mean_direction = np.zeros(3, dtype=np.float32)
        else:
            mean_direction = mean_direction / mean_direction_norm
    else:
        if mean_direction_norm < 1e-6:
            mean_direction = np.zeros(3, dtype=np.float32)
            direction_variation = 1.0
        else:
            mean_direction = mean_direction / mean_direction_norm
            direction_similarity = np.clip(np.abs(unit_directions @ mean_direction), 0.0, 1.0)
            direction_variation = float(np.mean(1.0 - direction_similarity))
        segment_unit = segments / np.maximum(segment_lengths[:, :, None], 1e-6)
        turns = np.clip(np.sum(segment_unit[:, :-1] * segment_unit[:, 1:], axis=2), -1.0, 1.0)
        curvature = float(np.mean(np.arccos(turns)))
        endpoint_cloud = np.concatenate([starts, ends])
        endpoint_dispersion = float(np.mean(np.linalg.norm(
            endpoint_cloud - endpoint_cloud.mean(axis=0), axis=1)) / max(mean_length, 1e-6))
        centers = cluster.mean(axis=1)
        spatial_dispersion = float(np.mean(np.linalg.norm(
            centers - centers.mean(axis=0), axis=1)) / max(mean_length, 1e-6))
    if not np.isfinite(mean_direction).all():
        raise ValueError("Mean direction contains non-finite values")
    return {
        "lengths": lengths,
        "mean_length": mean_length,
        "std_length": float(lengths.std()),
        "length_cv": float(lengths.std() / max(mean_length, 1e-6)) if len(cluster) > 1 else 0.0,
        "curvature": curvature,
        "endpoint_dispersion": endpoint_dispersion,
        "spatial_dispersion": spatial_dispersion,
        "direction_variation": direction_variation,
        "start_centroid": starts.mean(axis=0).astype(np.float32),
        "end_centroid": ends.mean(axis=0).astype(np.float32),
        "mean_direction": mean_direction.astype(np.float32),
    }


def compute_microcluster_statistics(
    clusters: Any,
    mapped_members: list[np.ndarray],
    streamlines: np.ndarray,
    radius_sample_max: int,
    seed: int,
    batch_size: int,
) -> tuple[list[Microcluster], float]:
    started = time.perf_counter()
    result: list[Microcluster] = []
    for cluster_id, cluster in enumerate(clusters):
        members = np.asarray(mapped_members[cluster_id], dtype=np.int64)
        selected = streamlines[members]
        centroid = canonical_direction(set_number_of_points(np.asarray(cluster.centroid), 32).astype(np.float32))
        centroid_distances = mdf_to_prototypes(selected, centroid[None], batch_size=batch_size)[:, 0]
        medoid_index = int(members[int(np.argmin(centroid_distances))])
        geometry = streamline_geometry(selected)
        sampled = len(members) > int(radius_sample_max)
        if sampled:
            rng = np.random.default_rng(seed + cluster_id)
            radius_ids = rng.choice(len(members), int(radius_sample_max), replace=False)
            radius = float(centroid_distances[radius_ids].mean())
        else:
            radius = float(centroid_distances.mean())
        result.append(Microcluster(
            microcluster_id=cluster_id,
            members=members,
            centroid=centroid,
            medoid_index=medoid_index,
            size=len(members),
            mean_length=geometry["mean_length"],
            std_length=geometry["std_length"],
            length_cv=geometry["length_cv"],
            curvature=geometry["curvature"],
            endpoint_dispersion=geometry["endpoint_dispersion"],
            spatial_dispersion=geometry["spatial_dispersion"],
            direction_variation=geometry["direction_variation"],
            radius=radius,
            radius_sampled=sampled,
            start_centroid=geometry["start_centroid"],
            end_centroid=geometry["end_centroid"],
            mean_direction=geometry["mean_direction"],
        ))
    return result, time.perf_counter() - started


def compute_complexity_scores(microclusters: list[Microcluster]) -> float:
    started = time.perf_counter()
    raw = np.asarray([[getattr(cluster, name) for name in COMPLEXITY_NAMES] for cluster in microclusters])
    scaled, _, _ = robust_scale(raw)
    for cluster, row in zip(microclusters, scaled):
        cluster.standardized = {name: float(value) for name, value in zip(COMPLEXITY_NAMES, row)}
        cluster.complexity_score = float(np.mean(row))
    return time.perf_counter() - started


def compute_microcluster_neighbor_graph(
    microclusters: list[Microcluster], neighbor_count: int
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    centroids = np.stack([cluster.centroid for cluster in microclusters])
    distances = mdf_to_prototypes(centroids, centroids, batch_size=max(1, len(centroids)))
    np.fill_diagonal(distances, np.inf)
    rows: list[dict[str, Any]] = []
    count = min(int(neighbor_count), max(0, len(microclusters) - 1))
    for cluster_id, cluster in enumerate(microclusters):
        neighbors = np.argsort(distances[cluster_id])[:count]
        cluster.neighbor_ids = [int(value) for value in neighbors]
        cluster.nearest_mdf = float(distances[cluster_id, neighbors[0]]) if count else math.inf
        endpoint_values = []
        for rank, neighbor_id in enumerate(neighbors, start=1):
            neighbor = microclusters[int(neighbor_id)]
            endpoint_value = endpoint_distance(cluster, neighbor)
            endpoint_values.append(endpoint_value)
            direction_value = 1.0 - abs(float(np.dot(cluster.mean_direction, neighbor.mean_direction)))
            rows.append({
                "microcluster_id": cluster_id,
                "neighbor_rank": rank,
                "neighbor_microcluster_id": int(neighbor_id),
                "centroid_mdf_distance": float(distances[cluster_id, neighbor_id]),
                "endpoint_distance": endpoint_value,
                "direction_distance": direction_value,
            })
        cluster.minimum_endpoint_distance = float(min(endpoint_values)) if endpoint_values else math.inf
    return rows, time.perf_counter() - started


def compute_ambiguity_scores(microclusters: list[Microcluster]) -> float:
    started = time.perf_counter()
    raw = np.asarray([
        cluster.radius / (cluster.nearest_mdf + EPS) + math.exp(-cluster.minimum_endpoint_distance / 10.0)
        for cluster in microclusters
    ])
    scaled, _, _ = robust_scale(raw)
    for cluster, raw_value, scaled_value in zip(microclusters, raw, scaled):
        cluster.raw_ambiguity = float(raw_value)
        cluster.ambiguity_score = float(scaled_value)
    return time.perf_counter() - started


def rank_microcluster_difficulty(
    microclusters: list[Microcluster], hard_ratio: float, complexity_weight: float, ambiguity_weight: float
) -> tuple[set[int], float]:
    started = time.perf_counter()
    for cluster in microclusters:
        cluster.difficulty_score = (float(complexity_weight) * cluster.complexity_score +
                                    float(ambiguity_weight) * cluster.ambiguity_score)
    order = sorted(range(len(microclusters)), key=lambda item: microclusters[item].difficulty_score, reverse=True)
    for rank, cluster_id in enumerate(order, start=1):
        microclusters[cluster_id].difficulty_rank = rank
    count = max(1, int(math.ceil(len(microclusters) * float(hard_ratio))))
    core_ids = set(order[:count])
    for cluster_id in core_ids:
        microclusters[cluster_id].is_hard_core = True
        for neighbor_id in microclusters[cluster_id].neighbor_ids:
            if neighbor_id not in core_ids:
                microclusters[neighbor_id].is_hard_neighbor = True
    return core_ids, time.perf_counter() - started


def build_disjoint_hard_regions(
    microclusters: list[Microcluster], core_ids: set[int]
) -> tuple[list[HardRegion], float]:
    started = time.perf_counter()
    cores = sorted(core_ids)
    neighborhoods = {core: {core, *microclusters[core].neighbor_ids} for core in cores}
    adjacency = {core: set() for core in cores}
    for position, first in enumerate(cores):
        for second in cores[position + 1:]:
            if neighborhoods[first] & neighborhoods[second]:
                adjacency[first].add(second)
                adjacency[second].add(first)
    components: list[list[int]] = []
    unseen = set(cores)
    while unseen:
        root = min(unseen)
        stack = [root]
        unseen.remove(root)
        component: list[int] = []
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in sorted(adjacency[current]):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        components.append(sorted(component))
    regions: list[HardRegion] = []
    assigned_microclusters: set[int] = set()
    for region_id, component in enumerate(components):
        all_ids = sorted(set().union(*(neighborhoods[core] for core in component)))
        overlap = assigned_microclusters & set(all_ids)
        if overlap:
            raise AssertionError(f"Hard-region microcluster overlap: {sorted(overlap)}")
        assigned_microclusters.update(all_ids)
        neighbor_ids = sorted(set(all_ids) - set(component))
        members = np.concatenate([microclusters[item].members for item in all_ids]).astype(np.int64)
        regions.append(HardRegion(region_id, component, neighbor_ids, all_ids, np.sort(members)))
        for cluster_id in all_ids:
            microclusters[cluster_id].region_id = region_id
    if len(np.unique(np.concatenate([region.members for region in regions]))) != sum(len(r.members) for r in regions):
        raise AssertionError("A streamline appears in multiple hard regions")
    return regions, time.perf_counter() - started


def select_representatives_for_microcluster(
    cluster: Microcluster,
    streamlines: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    target = int(np.clip(
        math.ceil(float(config["representative_scale"]) * math.sqrt(cluster.size)),
        int(config["representative_min"]),
        int(config["representative_max"]),
    ))
    target = min(target, cluster.size)
    members = cluster.members
    candidate_max = int(config["representative_candidate_max"])
    if len(members) > candidate_max:
        rng = np.random.default_rng(int(config["random_state"]) + cluster.microcluster_id)
        pool = rng.choice(members, candidate_max, replace=False)
        if cluster.medoid_index not in pool:
            pool[0] = cluster.medoid_index
        pool = np.unique(pool)
    else:
        pool = members.copy()
    selected = [cluster.medoid_index]
    if target == 1:
        return np.asarray(selected, dtype=np.int64)
    available = pool[pool != cluster.medoid_index]
    minimum_distance = mdf_to_prototypes(
        streamlines[available], streamlines[[cluster.medoid_index]],
        batch_size=int(config["distance_batch_size"]),
    )[:, 0]
    while len(selected) < target and len(available):
        next_position = int(np.argmax(minimum_distance))
        next_index = int(available[next_position])
        selected.append(next_index)
        new_distance = mdf_to_prototypes(
            streamlines[available], streamlines[[next_index]],
            batch_size=int(config["distance_batch_size"]),
        )[:, 0]
        minimum_distance = np.minimum(minimum_distance, new_distance)
        minimum_distance[next_position] = -1.0
    result = np.asarray(selected, dtype=np.int64)
    if len(np.unique(result)) != len(result):
        raise AssertionError(f"Duplicate representative in microcluster {cluster.microcluster_id}")
    return result


def assign_representative_weights(
    members: np.ndarray,
    representatives: np.ndarray,
    streamlines: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    weights = np.zeros(len(representatives), dtype=np.float64)
    for start in range(0, len(members), int(batch_size)):
        block_ids = members[start:start + int(batch_size)]
        distances = mdf_to_prototypes(
            streamlines[block_ids], streamlines[representatives], batch_size=len(block_ids)
        )
        nearest = np.argmin(distances, axis=1)
        weights += np.bincount(nearest, minlength=len(representatives))
    if int(weights.sum()) != len(members):
        raise AssertionError("Representative weights do not sum to microcluster size")
    return weights


def weighted_representative_medoid(
    representative_ids: np.ndarray,
    weights: np.ndarray,
    streamlines: np.ndarray,
    max_candidates: int,
    seed: int,
    batch_size: int,
) -> int:
    if len(representative_ids) == 1:
        return int(representative_ids[0])
    if len(representative_ids) > int(max_candidates):
        rng = np.random.default_rng(seed)
        candidate_positions = rng.choice(len(representative_ids), int(max_candidates), replace=False)
    else:
        candidate_positions = np.arange(len(representative_ids))
    candidates = representative_ids[candidate_positions]
    distances = mdf_to_prototypes(
        streamlines[representative_ids], streamlines[candidates], batch_size=batch_size
    )
    costs = (distances * weights[:, None]).sum(axis=0)
    return int(candidates[int(np.argmin(costs))])


def nonnegative_robust_distance_global(values: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Scale all distances in one region with one median and IQR."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Distance matrix must be two-dimensional")
    if not np.isfinite(values).all():
        raise ValueError("Distance matrix contains non-finite values")
    flat = values.reshape(-1)
    median = float(np.median(flat))
    q25, q75 = np.percentile(flat, [25, 75])
    iqr = max(float(q75 - q25), EPS)
    scaled = (values - median) / iqr
    minimum = float(np.min(scaled))
    scaled = np.clip(scaled - minimum, 0.0, 10.0)
    return scaled.astype(np.float32), {
        "median": median,
        "iqr": iqr,
        "nonnegative_shift": -minimum,
        "clip_min": 0.0,
        "clip_max": 10.0,
    }


def approximate_members_medoid(
    members: np.ndarray,
    streamlines: np.ndarray,
    candidate_max: int,
    evaluation_sample_max: int,
    random_state: int,
    batch_size: int,
) -> int:
    """Estimate a candidate medoid from the complete propagated subcluster."""
    members = np.asarray(members, dtype=np.int64)
    if len(members) == 0:
        raise ValueError("Cannot compute medoid for empty cluster")
    if len(members) == 1:
        return int(members[0])
    rng = np.random.default_rng(int(random_state))
    if len(members) > int(candidate_max):
        candidate_ids = rng.choice(members, int(candidate_max), replace=False)
    else:
        candidate_ids = members.copy()
    if len(members) > int(evaluation_sample_max):
        evaluation_ids = rng.choice(members, int(evaluation_sample_max), replace=False)
    else:
        evaluation_ids = members.copy()
    distances = mdf_to_prototypes(
        streamlines[evaluation_ids], streamlines[candidate_ids], batch_size=int(batch_size)
    )
    return int(candidate_ids[int(np.argmin(distances.mean(axis=0)))])


def build_candidate_from_members(
    candidate_id: int,
    candidate_type: str,
    members: np.ndarray,
    streamlines: np.ndarray,
    source_microcluster_ids: list[int],
    medoid_index: int,
    config: dict[str, Any],
    region_id: int | None = None,
    local_cluster_id: int | None = None,
    local_clusterer: str = "",
    complexity_score: float = math.nan,
    ambiguity_score: float = math.nan,
    difficulty_score: float = math.nan,
) -> CandidateCluster:
    geometry = streamline_geometry(streamlines[members])
    rng = np.random.default_rng(int(config["random_state"]) + candidate_id)
    radius_ids = members
    if len(radius_ids) > int(config["radius_sample_max"]):
        radius_ids = rng.choice(radius_ids, int(config["radius_sample_max"]), replace=False)
    radius = float(mdf_to_prototypes(
        streamlines[radius_ids], streamlines[[medoid_index]],
        batch_size=int(config["distance_batch_size"]),
    )[:, 0].mean())
    return CandidateCluster(
        candidate_id=candidate_id,
        candidate_type=candidate_type,
        members=np.sort(np.asarray(members, dtype=np.int64)),
        source_microcluster_ids=sorted(set(int(value) for value in source_microcluster_ids)),
        medoid=streamlines[medoid_index].copy(),
        medoid_index=int(medoid_index),
        start_centroid=geometry["start_centroid"],
        end_centroid=geometry["end_centroid"],
        mean_direction=geometry["mean_direction"],
        mean_length=geometry["mean_length"],
        radius=radius,
        region_id=region_id,
        local_cluster_id=local_cluster_id,
        local_clusterer=local_clusterer,
        complexity_score=complexity_score,
        ambiguity_score=ambiguity_score,
        difficulty_score=difficulty_score,
    )


def build_easy_candidates(
    microclusters: list[Microcluster], streamlines: np.ndarray, config: dict[str, Any]
) -> tuple[list[CandidateCluster], float]:
    started = time.perf_counter()
    candidates: list[CandidateCluster] = []
    for cluster in microclusters:
        if cluster.region_id is not None:
            continue
        candidates.append(build_candidate_from_members(
            candidate_id=len(candidates),
            candidate_type="easy_qb_microcluster",
            members=cluster.members,
            streamlines=streamlines,
            source_microcluster_ids=[cluster.microcluster_id],
            medoid_index=cluster.medoid_index,
            config=config,
            complexity_score=cluster.complexity_score,
            ambiguity_score=cluster.ambiguity_score,
            difficulty_score=cluster.difficulty_score,
        ))
    return candidates, time.perf_counter() - started


def process_hard_regions(
    regions: list[HardRegion],
    microclusters: list[Microcluster],
    quickbundles_labels: np.ndarray,
    streamlines: np.ndarray,
    config: dict[str, Any],
    candidate_start_id: int,
    logger: logging.Logger,
    memory: MemoryTracker,
) -> tuple[list[CandidateCluster], dict[str, float], list[dict[str, Any]], list[dict[str, Any]],
           list[dict[str, Any]], list[dict[str, Any]], np.ndarray, list[str]]:
    timing = {
        "representative_selection_time": 0.0,
        "representative_weight_assignment_time": 0.0,
        "idk_mapper_fit_time": 0.0,
        "representative_idk_transform_time": 0.0,
        "local_mbkmeans_time": 0.0,
        "boundary_detection_time": 0.0,
        "boundary_idk_transform_time": 0.0,
        "label_propagation_time": 0.0,
        "candidate_cluster_construction_time": 0.0,
    }
    representative_rows: list[dict[str, Any]] = []
    mapper_rows: list[dict[str, Any]] = []
    local_rows: list[dict[str, Any]] = []
    boundary_scaler_rows: list[dict[str, Any]] = []
    refined_candidates: list[CandidateCluster] = []
    all_boundary_indices: list[np.ndarray] = []
    clusterers: list[str] = []

    for region in regions:
        logger.info("Region %d: %d microclusters, %d streamlines", region.region_id,
                    len(region.microcluster_ids), len(region.members))
        selection_started = time.perf_counter()
        region_representatives: list[int] = []
        region_weights: list[float] = []
        representative_microclusters: list[int] = []
        centroid_flags: list[bool] = []
        per_microcluster: list[tuple[Microcluster, np.ndarray]] = []
        for microcluster_id in region.microcluster_ids:
            cluster = microclusters[microcluster_id]
            representatives = select_representatives_for_microcluster(cluster, streamlines, config)
            per_microcluster.append((cluster, representatives))
        timing["representative_selection_time"] += time.perf_counter() - selection_started

        weight_started = time.perf_counter()
        for cluster, representatives in per_microcluster:
            weights = assign_representative_weights(
                cluster.members, representatives, streamlines, int(config["distance_batch_size"])
            )
            for representative_index, weight in zip(representatives, weights):
                region_representatives.append(int(representative_index))
                region_weights.append(float(weight))
                representative_microclusters.append(cluster.microcluster_id)
                centroid_flags.append(int(representative_index) == cluster.medoid_index)
        timing["representative_weight_assignment_time"] += time.perf_counter() - weight_started
        representative_ids = np.asarray(region_representatives, dtype=np.int64)
        representative_weights = np.asarray(region_weights, dtype=np.float64)
        if int(representative_weights.sum()) != len(region.members):
            raise AssertionError(f"Region {region.region_id} representative weights do not sum to region size")
        for representative_id, (global_index, weight, microcluster_id, is_centroid) in enumerate(zip(
            representative_ids, representative_weights, representative_microclusters, centroid_flags
        )):
            representative_rows.append({
                "region_id": region.region_id,
                "microcluster_id": microcluster_id,
                "representative_id": representative_id,
                "original_streamline_index": int(global_index),
                "is_centroid_representative": bool(is_centroid),
                "representative_weight": float(weight),
                "represented_streamline_count": int(weight),
            })

        region_seed = int(config["random_state"]) + region.region_id
        mapper = FittedIDKMapper(int(config["idk_psi"]), int(config["idk_iterations"]), region_seed)
        fit_started = time.perf_counter()
        mapper.fit(streamlines[representative_ids].reshape(-1, 3))
        timing["idk_mapper_fit_time"] += time.perf_counter() - fit_started
        transform_started = time.perf_counter()
        representative_features = mapper.transform_streamlines(
            streamlines[representative_ids], int(config["idk_transform_batch_size"])
        )
        timing["representative_idk_transform_time"] += time.perf_counter() - transform_started
        if not np.isfinite(representative_features).all():
            raise AssertionError(f"Region {region.region_id} contains nonfinite IDK features")

        test_streamlines = streamlines[representative_ids[:min(3, len(representative_ids))]]
        state_before = mapper.basis_id, mapper.fit_call_count, np.stack(mapper.centers_).copy(), np.stack(mapper.radii_).copy()
        features_a = mapper.transform_streamlines(test_streamlines)
        features_b = mapper.transform_streamlines(test_streamlines)
        if not np.allclose(features_a, features_b):
            raise AssertionError(f"Region {region.region_id} IDK transform is not deterministic")
        if mapper.basis_id != state_before[0] or mapper.fit_call_count != state_before[1]:
            raise AssertionError(f"Region {region.region_id} transform modified mapper identity")
        if not np.array_equal(np.stack(mapper.centers_), state_before[2]) or not np.array_equal(
            np.stack(mapper.radii_), state_before[3]
        ):
            raise AssertionError(f"Region {region.region_id} transform modified mapper basis")

        local_k = int(np.clip(round(0.6 * len(region.microcluster_ids)), 2, 12))
        local_k = min(local_k, len(representative_ids))
        local_started = time.perf_counter()
        fallback_reason = ""
        if len(representative_ids) < 2:
            representative_labels = np.zeros(len(representative_ids), dtype=np.int32)
            local_clusterer = "SkippedSingleCandidate"
            local_k = 1
        else:
            try:
                if "sample_weight" not in inspect.signature(MiniBatchKMeans.fit).parameters:
                    raise TypeError("MiniBatchKMeans.fit lacks sample_weight")
                model = MiniBatchKMeans(
                    n_clusters=local_k,
                    n_init=10,
                    batch_size=min(4096, len(representative_ids)),
                    random_state=region_seed,
                )
                model.fit(representative_features, sample_weight=representative_weights)
                representative_labels = model.labels_.astype(np.int32)
                local_clusterer = "WeightedMiniBatchKMeans"
            except Exception as error:
                fallback_reason = f"{type(error).__name__}: {error}"
                model = KMeans(n_clusters=local_k, n_init=10, random_state=region_seed)
                model.fit(representative_features, sample_weight=representative_weights)
                representative_labels = model.labels_.astype(np.int32)
                local_clusterer = "WeightedKMeans"
                logger.warning("Region %d fell back to weighted KMeans: %s", region.region_id, fallback_reason)
        timing["local_mbkmeans_time"] += time.perf_counter() - local_started
        clusterers.append(local_clusterer)
        unique_local = np.unique(representative_labels)
        label_remap = {int(old): new for new, old in enumerate(unique_local)}
        representative_labels = np.asarray([label_remap[int(value)] for value in representative_labels], dtype=np.int32)
        local_k_actual = len(unique_local)

        prototypes = np.empty((local_k_actual, mapper.feature_dimension), dtype=np.float32)
        local_medoid_indices = np.empty(local_k_actual, dtype=np.int64)
        for local_cluster_id in range(local_k_actual):
            mask = representative_labels == local_cluster_id
            prototypes[local_cluster_id] = np.average(
                representative_features[mask], axis=0, weights=representative_weights[mask]
            )
            local_medoid_indices[local_cluster_id] = weighted_representative_medoid(
                representative_ids[mask], representative_weights[mask], streamlines,
                int(config["medoid_candidate_max"]), region_seed + local_cluster_id,
                int(config["distance_batch_size"]),
            )
        if prototypes.shape[1] != mapper.feature_dimension:
            raise AssertionError("IDK prototype dimension differs from mapper basis")

        detection_started = time.perf_counter()
        geometric_distances = mdf_to_prototypes(
            streamlines[region.members], streamlines[local_medoid_indices],
            batch_size=int(config["distance_batch_size"]),
        )
        nearest = np.argmin(geometric_distances, axis=1).astype(np.int32)
        if local_k_actual > 1:
            nearest_two = np.partition(geometric_distances, kth=1, axis=1)[:, :2]
            nearest_two.sort(axis=1)
            confidence = (nearest_two[:, 1] - nearest_two[:, 0]) / (nearest_two[:, 1] + EPS)
        else:
            confidence = np.ones(len(region.members), dtype=np.float32)
        representative_lookup = {int(global_id): int(label) for global_id, label in zip(
            representative_ids, representative_labels
        )}
        is_representative = np.isin(region.members, representative_ids)
        boundary_mask = (~is_representative) & (confidence < float(config["boundary_confidence_threshold"]))
        boundary_members = region.members[boundary_mask]
        timing["boundary_detection_time"] += time.perf_counter() - detection_started

        propagation_started = time.perf_counter()
        region_labels = nearest.copy()
        for position, global_id in enumerate(region.members):
            if int(global_id) in representative_lookup:
                region_labels[position] = representative_lookup[int(global_id)]
        timing["label_propagation_time"] += time.perf_counter() - propagation_started
        if len(boundary_members):
            boundary_transform_started = time.perf_counter()
            boundary_features = mapper.transform_streamlines(
                streamlines[boundary_members], int(config["idk_transform_batch_size"])
            )
            timing["boundary_idk_transform_time"] += time.perf_counter() - boundary_transform_started
            fusion_started = time.perf_counter()
            if boundary_features.shape[1] != mapper.feature_dimension:
                raise AssertionError("Boundary IDK features use a different feature dimension")
            boundary_idk_distances = np.linalg.norm(
                boundary_features[:, None] - prototypes[None], axis=2
            )
            boundary_mdf_distances = geometric_distances[boundary_mask]
            scaled_boundary_mdf, mdf_scaler = nonnegative_robust_distance_global(boundary_mdf_distances)
            scaled_boundary_idk, idk_scaler = nonnegative_robust_distance_global(boundary_idk_distances)
            fused = (
                float(config["boundary_mdf_weight"]) * scaled_boundary_mdf +
                float(config["boundary_idk_weight"]) * scaled_boundary_idk
            )
            for distance_type, scaler in (("MDF", mdf_scaler), ("IDK", idk_scaler)):
                boundary_scaler_rows.append({
                    "region_id": region.region_id,
                    "distance_type": distance_type,
                    **scaler,
                })
            region_labels[boundary_mask] = np.argmin(fused, axis=1).astype(np.int32)
            all_boundary_indices.append(boundary_members)
            timing["label_propagation_time"] += time.perf_counter() - fusion_started
        else:
            boundary_features = np.empty((0, mapper.feature_dimension), dtype=np.float32)
        if len(region_labels) != len(region.members) or np.any(region_labels < 0):
            raise AssertionError(f"Region {region.region_id} local labels are incomplete")

        candidate_started = time.perf_counter()
        for local_cluster_id in range(local_k_actual):
            members = region.members[region_labels == local_cluster_id]
            if not len(members):
                continue
            source_ids = np.unique(quickbundles_labels[members]).astype(int).tolist()
            candidate_id = candidate_start_id + len(refined_candidates)
            representative_stage_medoid = int(local_medoid_indices[local_cluster_id])
            updated_medoid_index = approximate_members_medoid(
                members=members,
                streamlines=streamlines,
                candidate_max=int(config["final_medoid_candidate_max"]),
                evaluation_sample_max=int(config["final_medoid_evaluation_max"]),
                random_state=region_seed + 1000 + local_cluster_id,
                batch_size=int(config["distance_batch_size"]),
            )
            refined_candidates.append(build_candidate_from_members(
                candidate_id=candidate_id,
                candidate_type="local_idk_mbk_subcluster",
                members=members,
                streamlines=streamlines,
                source_microcluster_ids=source_ids,
                medoid_index=updated_medoid_index,
                config=config,
                region_id=region.region_id,
                local_cluster_id=local_cluster_id,
                local_clusterer=local_clusterer,
            ))
            mask = representative_labels == local_cluster_id
            local_rows.append({
                "region_id": region.region_id,
                "local_cluster_id": local_cluster_id,
                "candidate_id": candidate_id,
                "streamline_count": len(members),
                "representative_count": int(mask.sum()),
                "representative_weight_sum": float(representative_weights[mask].sum()),
                "geometric_medoid_streamline_index": updated_medoid_index,
                "representative_stage_medoid_index": representative_stage_medoid,
                "post_propagation_medoid_index": updated_medoid_index,
                "medoid_was_updated": representative_stage_medoid != updated_medoid_index,
                "start_centroid": vector_text(refined_candidates[-1].start_centroid),
                "end_centroid": vector_text(refined_candidates[-1].end_centroid),
                "mean_direction": vector_text(refined_candidates[-1].mean_direction),
                "mean_length": refined_candidates[-1].mean_length,
                "local_clusterer": local_clusterer,
                "basis_id": mapper.basis_id,
            })
        timing["candidate_cluster_construction_time"] += time.perf_counter() - candidate_started

        mapper_rows.append({
            "region_id": region.region_id,
            "psi": mapper.psi,
            "n_iterations": mapper.n_iterations,
            "random_state": mapper.random_state,
            "feature_dimension": mapper.feature_dimension,
            "fit_point_count": mapper.fit_point_count,
            "representative_count": len(representative_ids),
            "basis_id": mapper.basis_id,
            "fit_call_count": mapper.fit_call_count,
            "transform_call_count": mapper.transform_call_count,
            "boundary_streamline_count": len(boundary_members),
            "local_cluster_count_requested": local_k,
            "local_cluster_count_actual": local_k_actual,
            "local_clusterer": local_clusterer,
            "fallback_reason": fallback_reason,
            "basis_consistency_passed": bool(
                mapper.is_fitted and mapper.fit_call_count == 1 and
                representative_features.shape[1] == mapper.feature_dimension and
                prototypes.shape[1] == mapper.feature_dimension and
                boundary_features.shape[1] == mapper.feature_dimension
            ),
        })
        if mapper.fit_call_count != 1:
            raise AssertionError(f"Region {region.region_id} mapper fit count is not one")
        memory.checkpoint(f"after_idk_region_{region.region_id}")
        logger.info("Region %d complete: %d representatives, %d local clusters, %d boundary streamlines",
                    region.region_id, len(representative_ids), local_k_actual, len(boundary_members))

    boundary_indices = (np.sort(np.concatenate(all_boundary_indices)) if all_boundary_indices
                        else np.empty(0, dtype=np.int64))
    return (refined_candidates, timing, representative_rows, mapper_rows, local_rows,
            boundary_scaler_rows, boundary_indices, sorted(set(clusterers)))


def validate_candidate_partition(candidates: list[CandidateCluster], total: int) -> None:
    if not candidates:
        raise AssertionError("No candidate clusters were produced")
    members = np.concatenate([candidate.members for candidate in candidates])
    if len(members) != total:
        raise AssertionError(f"Candidate member count {len(members)} differs from N={total}")
    unique = np.unique(members)
    if len(unique) != total or not np.array_equal(unique, np.arange(total)):
        raise AssertionError("Candidate clusters do not form an exact partition")


def candidate_rows(candidates: list[CandidateCluster]) -> list[dict[str, Any]]:
    return [{
        "candidate_id": candidate.candidate_id,
        "candidate_type": candidate.candidate_type,
        "region_id": "" if candidate.region_id is None else candidate.region_id,
        "local_cluster_id": "" if candidate.local_cluster_id is None else candidate.local_cluster_id,
        "source_microcluster_ids": index_text(candidate.source_microcluster_ids),
        "member_indices": index_text(candidate.members),
        "streamline_count": len(candidate.members),
        "medoid_streamline_index": candidate.medoid_index,
        "start_centroid": vector_text(candidate.start_centroid),
        "end_centroid": vector_text(candidate.end_centroid),
        "mean_direction": vector_text(candidate.mean_direction),
        "mean_length": candidate.mean_length,
        "within_cluster_mdf_radius": candidate.radius,
        "complexity_score": candidate.complexity_score,
        "ambiguity_score": candidate.ambiguity_score,
        "difficulty_score": candidate.difficulty_score,
        "local_clusterer": candidate.local_clusterer,
    } for candidate in candidates]


def compute_candidate_pairwise_distances(
    candidates: list[CandidateCluster], config: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any], float]:
    started = time.perf_counter()
    count = len(candidates)
    medoids = np.stack([candidate.medoid for candidate in candidates])
    mdf = mdf_to_prototypes(medoids, medoids, batch_size=max(1, count)).astype(np.float64)
    endpoint = np.zeros((count, count), dtype=np.float64)
    direction = np.zeros((count, count), dtype=np.float64)
    length = np.zeros((count, count), dtype=np.float64)
    for first in range(count):
        for second in range(first + 1, count):
            endpoint_value = endpoint_distance(candidates[first], candidates[second])
            direction_value = 1.0 - abs(float(np.dot(
                candidates[first].mean_direction, candidates[second].mean_direction
            )))
            length_value = abs(candidates[first].mean_length - candidates[second].mean_length) / max(
                candidates[first].mean_length, candidates[second].mean_length, EPS
            )
            endpoint[first, second] = endpoint[second, first] = endpoint_value
            direction[first, second] = direction[second, first] = direction_value
            length[first, second] = length[second, first] = length_value
    upper = np.triu_indices(count, 1)
    components = {"mdf": mdf, "endpoint": endpoint, "direction": direction, "length": length}
    scaled_components: dict[str, np.ndarray] = {}
    scalers: dict[str, Any] = {}
    for name, matrix in components.items():
        values = matrix[upper]
        median = float(np.median(values))
        q25, q75 = np.percentile(values, [25, 75])
        iqr = max(float(q75 - q25), EPS)
        scaled_values = (values - median) / iqr
        shift = -float(np.min(scaled_values))
        scaled_values = np.clip(scaled_values + shift, 0.0, 10.0)
        scaled_matrix = np.zeros_like(matrix)
        scaled_matrix[upper] = scaled_values
        scaled_matrix[(upper[1], upper[0])] = scaled_values
        scaled_components[name] = scaled_matrix
        scalers[name] = {"median": median, "iqr": iqr, "nonnegative_shift": shift, "clip": [0, 10]}
    combined = (
        float(config["global_mdf_weight"]) * scaled_components["mdf"] +
        float(config["global_endpoint_weight"]) * scaled_components["endpoint"] +
        float(config["global_direction_weight"]) * scaled_components["direction"] +
        float(config["global_length_weight"]) * scaled_components["length"]
    )
    np.fill_diagonal(combined, np.inf)
    return combined, scalers, time.perf_counter() - started


def weighted_agglomerative_merge(
    candidates: list[CandidateCluster], distances: np.ndarray, k_final: int
) -> tuple[list[list[int]], list[dict[str, Any]], float]:
    started = time.perf_counter()
    if len(candidates) < int(k_final):
        raise RuntimeError(f"Only {len(candidates)} candidates are available for K={k_final}")
    active: dict[int, dict[str, Any]] = {
        index: {"candidate_ids": [index], "size": len(candidate.members)}
        for index, candidate in enumerate(candidates)
    }
    distance_map: dict[tuple[int, int], float] = {}
    for first in range(len(candidates)):
        for second in range(first + 1, len(candidates)):
            distance_map[(first, second)] = float(distances[first, second])
    next_id = len(candidates)
    history: list[dict[str, Any]] = []
    while len(active) > int(k_final):
        active_ids = set(active)
        valid_pairs = ((pair, value) for pair, value in distance_map.items()
                       if pair[0] in active_ids and pair[1] in active_ids)
        (first, second), merge_distance = min(valid_pairs, key=lambda item: (item[1], item[0]))
        first_size = int(active[first]["size"])
        second_size = int(active[second]["size"])
        merged_size = first_size + second_size
        other_ids = sorted(active_ids - {first, second})
        new_distances: dict[int, float] = {}
        for other in other_ids:
            first_key = tuple(sorted((first, other)))
            second_key = tuple(sorted((second, other)))
            new_distances[other] = (
                first_size * distance_map[first_key] + second_size * distance_map[second_key]
            ) / merged_size
        merged_candidates = active[first]["candidate_ids"] + active[second]["candidate_ids"]
        del active[first]
        del active[second]
        active[next_id] = {"candidate_ids": merged_candidates, "size": merged_size}
        for other, value in new_distances.items():
            distance_map[tuple(sorted((next_id, other)))] = float(value)
        history.append({
            "merge_step": len(history) + 1,
            "cluster_a": first,
            "cluster_b": second,
            "merge_distance": merge_distance,
            "size_a": first_size,
            "size_b": second_size,
            "merged_size": merged_size,
            "new_cluster_id": next_id,
            "remaining_cluster_count": len(active),
        })
        next_id += 1
    groups = [active[cluster_id]["candidate_ids"] for cluster_id in sorted(active)]
    return groups, history, time.perf_counter() - started


def map_final_labels_to_streamlines(
    groups: list[list[int]], candidates: list[CandidateCluster], total: int
) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    predicted = np.full(total, -1, dtype=np.int32)
    for final_label, candidate_ids in enumerate(groups):
        for candidate_id in candidate_ids:
            members = candidates[candidate_id].members
            if np.any(predicted[members] >= 0):
                raise AssertionError("Final candidate groups overlap")
            predicted[members] = final_label
    if np.any(predicted < 0):
        raise AssertionError("Final labels do not cover every streamline")
    return predicted, time.perf_counter() - started


def load_subject_ground_truth(path: Path, original_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    labels = np.load(path, allow_pickle=False)
    class_names = labels["class_names"].astype(str)
    counts = labels["counts"].astype(np.int64)
    full = np.repeat(np.arange(len(class_names), dtype=np.int32), counts)
    if len(original_indices) and int(original_indices.max()) >= len(full):
        raise ValueError("A valid streamline index exceeds the ground-truth array")
    return full[original_indices], class_names, len(full)


def evaluate_final_clustering(
    true_labels: np.ndarray,
    predicted: np.ndarray,
    class_names: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]],
           list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]],
           list[dict[str, Any]], list[dict[str, Any]]]:
    true_ids = np.arange(len(class_names), dtype=int)
    predicted_ids = np.unique(predicted)
    contingency = np.zeros((len(true_ids), len(predicted_ids)), dtype=np.int64)
    for true_id in true_ids:
        selected = true_labels == true_id
        contingency[true_id] = np.bincount(predicted[selected], minlength=len(predicted_ids))[:len(predicted_ids)]
    rows, columns = linear_sum_assignment(-contingency)
    predicted_to_true = {int(predicted_ids[column]): int(row) for row, column in zip(rows, columns)}
    true_to_predicted = {truth: cluster for cluster, truth in predicted_to_true.items()}
    aligned = np.asarray([predicted_to_true.get(int(value), -1) for value in predicted], dtype=np.int32)
    per_bundle: list[dict[str, Any]] = []
    precision_values: list[float] = []
    recall_values: list[float] = []
    dice_values: list[float] = []
    jaccard_values: list[float] = []
    for true_id, class_name in enumerate(class_names):
        matched = true_to_predicted.get(true_id, -1)
        truth = true_labels == true_id
        estimate = aligned == true_id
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
        per_bundle.append({
            "bundle_id": true_id,
            "bundle_name": str(class_name),
            "matched_cluster": matched,
            "intersection": intersection,
            "cluster_size": cluster_size,
            "bundle_size": bundle_size,
            "cluster_purity_precision": precision,
            "original_bundle_recall": recall,
            "dice": dice,
            "jaccard": jaccard,
        })
    purity = sum(int(contingency[:, column].max(initial=0)) for column in range(contingency.shape[1])) / len(true_labels)
    metrics = {
        "dice": float(np.mean(dice_values)),
        "f1": float(np.mean(dice_values)),
        "ari": float(adjusted_rand_score(true_labels, predicted)),
        "nmi": float(normalized_mutual_info_score(true_labels, predicted)),
        "purity": float(purity),
        "precision": float(np.mean(precision_values)),
        "recall": float(np.mean(recall_values)),
        "jaccard": float(np.mean(jaccard_values)),
        "predicted_cluster_count": int(len(predicted_ids)),
        "true_bundle_count": int(len(class_names)),
    }
    dice_matrix = np.zeros_like(contingency.T, dtype=np.float64)
    for cluster_id in predicted_ids:
        cluster_size = int(np.count_nonzero(predicted == cluster_id))
        for true_id in true_ids:
            intersection = int(contingency[true_id, cluster_id])
            bundle_size = int(np.count_nonzero(true_labels == true_id))
            dice_matrix[cluster_id, true_id] = 2 * intersection / (cluster_size + bundle_size)
    matrix_rows = []
    for cluster_id in predicted_ids:
        row = {"predicted_cluster": int(cluster_id)}
        row.update({str(name): float(dice_matrix[cluster_id, true_id]) for true_id, name in enumerate(class_names)})
        matrix_rows.append(row)
    cluster_best_rows = []
    for cluster_id in predicted_ids:
        best = int(np.argmax(dice_matrix[cluster_id]))
        cluster_best_rows.append({
            "predicted_cluster": int(cluster_id),
            "best_bundle_id": best,
            "best_bundle_name": str(class_names[best]),
            "dice": float(dice_matrix[cluster_id, best]),
        })
    bundle_best_rows = []
    for true_id, name in enumerate(class_names):
        best = int(np.argmax(dice_matrix[:, true_id]))
        bundle_best_rows.append({
            "bundle_id": true_id,
            "bundle_name": str(name),
            "best_predicted_cluster": best,
            "dice": float(dice_matrix[best, true_id]),
        })
    matched_predicted_ids = set(predicted_to_true)
    unmatched_rows: list[dict[str, Any]] = []
    for cluster_id in predicted_ids:
        cluster_id = int(cluster_id)
        if cluster_id in matched_predicted_ids:
            continue
        cluster_size = int(np.count_nonzero(predicted == cluster_id))
        intersections = contingency[:, cluster_id]
        best_bundle_id = int(np.argmax(intersections))
        intersection = int(intersections[best_bundle_id])
        bundle_size = int(np.count_nonzero(true_labels == best_bundle_id))
        precision = intersection / cluster_size if cluster_size else 0.0
        recall = intersection / bundle_size if bundle_size else 0.0
        dice = 2 * intersection / (cluster_size + bundle_size) if cluster_size + bundle_size else 0.0
        unmatched_rows.append({
            "predicted_cluster": cluster_id,
            "cluster_size": cluster_size,
            "best_bundle_id": best_bundle_id,
            "best_bundle_name": str(class_names[best_bundle_id]),
            "intersection": intersection,
            "best_bundle_precision": precision,
            "best_bundle_recall": recall,
            "best_bundle_dice": dice,
        })
    fragmentation_rows: list[dict[str, Any]] = []
    for true_id, name in enumerate(class_names):
        counts = contingency[true_id].astype(np.float64)
        positive = counts[counts > 0]
        sorted_counts = np.sort(positive)[::-1]
        bundle_size = int(counts.sum())
        probabilities = positive / max(float(positive.sum()), EPS)
        fragmentation_rows.append({
            "bundle_id": true_id,
            "bundle_name": str(name),
            "bundle_size": bundle_size,
            "nonzero_predicted_cluster_count": len(positive),
            "largest_cluster_recall": float(sorted_counts[:1].sum() / bundle_size),
            "top2_cumulative_recall": float(sorted_counts[:2].sum() / bundle_size),
            "top3_cumulative_recall": float(sorted_counts[:3].sum() / bundle_size),
            "entropy": float(-np.sum(probabilities * np.log(probabilities + EPS))),
        })
    mixing_rows: list[dict[str, Any]] = []
    for cluster_id in predicted_ids:
        cluster_id = int(cluster_id)
        counts = contingency[:, cluster_id].astype(np.float64)
        order = np.argsort(counts)[::-1]
        cluster_size = int(counts.sum())
        positive = counts[counts > 0]
        probabilities = positive / max(float(positive.sum()), EPS)
        first = int(order[0])
        second = int(order[1]) if len(order) > 1 else first
        mixing_rows.append({
            "predicted_cluster": cluster_id,
            "cluster_size": cluster_size,
            "nonzero_true_bundle_count": int(np.count_nonzero(counts)),
            "dominant_bundle": str(class_names[first]),
            "dominant_bundle_proportion": float(counts[first] / cluster_size),
            "second_bundle": str(class_names[second]),
            "second_bundle_proportion": float(counts[second] / cluster_size),
            "entropy": float(-np.sum(probabilities * np.log(probabilities + EPS))),
        })
    return (metrics, per_bundle, matrix_rows, cluster_best_rows, bundle_best_rows,
            unmatched_rows, fragmentation_rows, mixing_rows)


def collect_environment() -> dict[str, Any]:
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_commit = "unavailable"
    virtual_memory = psutil.virtual_memory() if psutil is not None else None
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "dipy": dipy.__version__,
        "operating_system": platform.platform(),
        "cpu_model": platform.processor() or "unavailable",
        "cpu_logical_count": os.cpu_count(),
        "total_memory_gb": virtual_memory.total / (1024.0**3) if virtual_memory else None,
        "available_memory_gb": virtual_memory.available / (1024.0**3) if virtual_memory else None,
        "git_commit": git_commit,
    }


def microcluster_rows(microclusters: list[Microcluster]) -> list[dict[str, Any]]:
    rows = []
    for cluster in microclusters:
        row = {
            "microcluster_id": cluster.microcluster_id,
            "member_indices": index_text(cluster.members),
            "size": cluster.size,
            "centroid_streamline": vector_text(cluster.centroid.reshape(-1)),
            "closest_real_streamline_to_centroid": cluster.medoid_index,
            "mean_length": cluster.mean_length,
            "std_length": cluster.std_length,
            "length_coefficient_of_variation": cluster.length_cv,
            "mean_curvature": cluster.curvature,
            "endpoint_spread": cluster.endpoint_dispersion,
            "spatial_spread": cluster.spatial_dispersion,
            "direction_variation": cluster.direction_variation,
            "within_cluster_mdf_radius": cluster.radius,
            "radius_sampled": cluster.radius_sampled,
            "start_centroid": vector_text(cluster.start_centroid),
            "end_centroid": vector_text(cluster.end_centroid),
            "mean_direction": vector_text(cluster.mean_direction),
            "nearest_mdf_distance": cluster.nearest_mdf,
            "minimum_endpoint_distance": cluster.minimum_endpoint_distance,
            "raw_ambiguity": cluster.raw_ambiguity,
            "standardized_ambiguity": cluster.ambiguity_score,
            "complexity_score": cluster.complexity_score,
            "difficulty_score": cluster.difficulty_score,
            "difficulty_rank": cluster.difficulty_rank,
            "is_hard_core": cluster.is_hard_core,
            "is_hard_neighbor": cluster.is_hard_neighbor,
            "is_in_hard_region": cluster.region_id is not None,
            "region_id": "" if cluster.region_id is None else cluster.region_id,
        }
        row.update({f"standardized_{name}": cluster.standardized[name] for name in COMPLEXITY_NAMES})
        rows.append(row)
    return rows


def generate_markdown_report(
    config: dict[str, Any],
    metrics: dict[str, Any],
    scale: dict[str, Any],
    timing: dict[str, float],
    memory: MemoryTracker,
    microclusters: list[Microcluster],
    regions: list[HardRegion],
    mapper_rows: list[dict[str, Any]],
    candidates: list[CandidateCluster],
    per_bundle: list[dict[str, Any]],
    clusterers: list[str],
) -> str:
    sizes = np.asarray([cluster.size for cluster in microclusters])
    focus_names = {"MdLF_L", "MdLF_R", "OR_ML_L", "OR_ML_R", "SLF_L", "SLF_R"}
    focus = [row for row in per_bundle if row["bundle_name"] in focus_names]
    best = sorted(per_bundle, key=lambda row: row["dice"], reverse=True)[:5]
    worst = sorted(per_bundle, key=lambda row: row["dice"])[:5]
    bundle_lines = [
        f"| {row['bundle_name']} | {row['matched_cluster']} | {row['dice']:.4f} | "
        f"{row['cluster_purity_precision']:.4f} | {row['original_bundle_recall']:.4f} | {row['jaccard']:.4f} |"
        for row in per_bundle
    ]
    focus_lines = [
        f"| {row['bundle_name']} | {row['matched_cluster']} | {row['dice']:.4f} | "
        f"{row['cluster_purity_precision']:.4f} | {row['original_bundle_recall']:.4f} | {row['jaccard']:.4f} |"
        for row in focus
    ] or ["| 无 | - | NaN | NaN | NaN | NaN |"]
    mapper_lines = [
        f"| {row['region_id']} | {row['basis_id'][:16]}... | {row['fit_call_count']} | "
        f"{row['representative_count']} | {row['boundary_streamline_count']} | {row['local_clusterer']} |"
        for row in mapper_rows
    ]
    time_names = [
        "quickbundles_time", "microcluster_statistics_time", "complexity_scoring_time",
        "microcluster_neighbor_time", "ambiguity_scoring_time", "hard_region_construction_time",
        "representative_selection_time", "representative_weight_assignment_time", "idk_mapper_fit_time",
        "representative_idk_transform_time", "local_mbkmeans_time", "boundary_detection_time",
        "boundary_idk_transform_time", "label_propagation_time", "candidate_cluster_construction_time",
        "global_distance_matrix_time", "global_merge_time", "final_label_mapping_time", "total_algorithm_time",
    ]
    time_lines = [f"| {name} | {timing.get(name, 0.0):.3f} |" for name in time_names]
    easy_count = sum(candidate.candidate_type == "easy_qb_microcluster" for candidate in candidates)
    refined_count = len(candidates) - easy_count
    return f"""# 被试1148 QB-HardIDK-Agglo实验报告

## 1. 实验方法

QuickBundles首先将全脑流线划分为几何微簇。低困难度微簇保持完整，并直接作为全局候选簇。困难区域仅对代表流线拟合局部IDK特征映射器，并在IDK特征上使用带权MiniBatchKMeans进行局部聚类。低置信度边界流线使用同一个已拟合IDK映射器进行特征变换。最后，所有简单微簇和困难区域精炼子簇通过基于MDF、端点、方向和长度距离的加权凝聚方法统一合并为36簇。

IDK在本实验中只负责特征映射，实际局部聚类器为：{', '.join(clusterers)}。

## 2. 数据概况

- 被试编号：sub-1148
- 全脑数据：`{config['whole_brain_path']}`
- 全脑输入流线数：{scale['total_input_streamlines']:,}
- 有效流线数：{scale['valid_streamlines']:,}
- 真实bundle数量：{metrics['true_bundle_count']}

## 3. QuickBundles结果

- 微簇数量：{len(microclusters)}
- 微簇大小均值/中位数：{sizes.mean():.2f} / {np.median(sizes):.2f}
- 微簇大小最小值/最大值：{sizes.min()} / {sizes.max()}
- 单流线微簇数量：{int(np.count_nonzero(sizes == 1))}
- 平均簇内MDF半径：{np.mean([cluster.radius for cluster in microclusters]):.4f} mm

## 4. 困难区域统计

- 核心困难微簇数量：{scale['hard_core_microcluster_count']}
- 困难区域微簇数量：{scale['hard_region_microcluster_count']}
- 困难区域数量：{len(regions)}
- 困难区域流线数量：{scale['hard_region_streamline_count']:,}
- 困难区域流线比例：{scale['hard_region_streamline_ratio']:.4%}

## 5. IDK统计

- IDK mapper数量：{len(mapper_rows)}
- 每个mapper仅拟合一次：{all(row['fit_call_count'] == 1 for row in mapper_rows)}
- 代表流线数量及比例：{scale['representative_streamline_count']:,} / {scale['representative_streamline_ratio']:.4%}
- 边界流线数量及比例：{scale['boundary_streamline_count']:,} / {scale['boundary_streamline_ratio']:.4%}
- IDK拟合时间：{timing['idk_mapper_fit_time']:.3f} s
- 代表流线transform时间：{timing['representative_idk_transform_time']:.3f} s
- 边界流线transform时间：{timing['boundary_idk_transform_time']:.3f} s

| 区域 | basis_id | fit次数 | 代表流线 | 边界流线 | 局部聚类器 |
| ---: | --- | ---: | ---: | ---: | --- |
{chr(10).join(mapper_lines)}

## 6. 全局候选簇统计

- 简单QuickBundles候选簇数量：{easy_count}
- 困难区域精炼子簇数量：{refined_count}
- 合并前候选簇数量：{len(candidates)}
- 最终簇数量：{metrics['predicted_cluster_count']}
- 全局距离与合并时间：{timing['global_distance_matrix_time'] + timing['global_merge_time']:.3f} s
- 最终簇大小最小值/中位数/最大值：{scale['final_cluster_size_min']:,} / {scale['final_cluster_size_median']:.1f} / {scale['final_cluster_size_max']:,}
- 最大簇占全脑比例：{scale['final_cluster_size_max_ratio']:.4%}

## 7. 整体聚类结果

| Subject | Method | Dice | ARI | NMI | Purity | Precision | Recall | Jaccard | Time/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sub-1148 | {METHOD_NAME} | {metrics['dice']:.4f} | {metrics['ari']:.4f} | {metrics['nmi']:.4f} | {metrics['purity']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['jaccard']:.4f} | {timing['total_algorithm_time']:.3f} |

## 8. 束级聚类结果

| Bundle | 匹配簇 | Dice | Precision | Recall | Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(bundle_lines)}

### 六条共同纤维束

| Bundle | 匹配簇 | Dice | Precision | Recall | Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(focus_lines)}

## 9. 时间与内存

| 阶段 | 时间/s |
| --- | ---: |
{chr(10).join(time_lines)}

- 末次RSS：{memory.rss_mb():.2f} MB
- 观测峰值RSS：{memory.peak_mb:.2f} MB
- 此处峰值为阶段检查点和进程RSS观测值，不等同于操作系统级精确峰值内存。

## 10. 结果分析

被试1148上的单被试结果表明该方法能够完成全脑流线的粗到细聚类流程。困难区域覆盖全脑流线的{scale['hard_region_streamline_ratio']:.2%}，IDK只对这些区域的代表流线以及低置信度边界流线执行局部映射。合并前共有{len(candidates)}个候选簇，数量足以凝聚为36簇。最终最大簇包含{scale['final_cluster_size_max']:,}条流线，占全脑{scale['final_cluster_size_max_ratio']:.2%}；该大小分布需结合束级结果判断是否存在过度合并。

Dice较高的bundle为：{', '.join(f"{row['bundle_name']} ({row['dice']:.3f})" for row in best)}。Dice较低的bundle为：{', '.join(f"{row['bundle_name']} ({row['dice']:.3f})" for row in worst)}。误差可能来自QuickBundles早期错误合并、困难度指标遗漏、代表流线不足、局部簇数启发式设置，以及全局凝聚阶段跨解剖束错误合并。由于本任务没有运行对比方法，不能据此判断新方法优于任何基线。

## 11. 局限性

1. 当前仅测试1名被试。
2. 本任务没有运行对比实验，不能判断方法是否优于基线。
3. 困难比例、邻居数和全局距离权重尚未系统优化。
4. K=36是预设聚类数，并非算法自动推断。
    5. 单被试结果不能用于统计显著性结论。
"""


def generate_order_fixed_report_sections(
    config: dict[str, Any],
    metrics: dict[str, Any],
    scale: dict[str, Any],
    assertions: dict[str, bool],
    fragmentation_rows: list[dict[str, Any]],
    timing: dict[str, float],
) -> str:
    """Append diagnostics introduced by the order-isolation revision."""
    most_fragmented = sorted(
        fragmentation_rows,
        key=lambda row: (row["largest_cluster_recall"], -row["nonzero_predicted_cluster_count"]),
    )[:5]
    fragmentation_lines = [
        f"| {row['bundle_name']} | {row['nonzero_predicted_cluster_count']} | "
        f"{row['largest_cluster_recall']:.4f} | {row['top3_cumulative_recall']:.4f} |"
        for row in most_fragmented
    ]
    return f"""

## 12. QuickBundles顺序隔离

- QuickBundles输入已打乱：{assertions['quickbundles_input_was_shuffled']}
- 随机种子：{config['random_state']}
- 排列为完整双射：{assertions['quickbundles_permutation_is_bijective']}
- 微簇成员已映射回内部索引：{assertions['quickbundles_members_mapped_to_internal_indices']}
- QuickBundles metric：MDF_12points

为避免参考bundle按固定顺序拼接所产生的顺序信息影响，QuickBundles输入在固定随机种子下进行随机排列。QuickBundles微簇成员随后被映射回预处理流线的内部索引空间，后续聚类和评价均使用映射后的成员索引。

## 13. 边界距离标准化

MDF距离和IDK距离分别在每个困难区域内使用统一的median-IQR尺度，不再按局部原型列分别标准化。边界融合权重为MDF={config['boundary_mdf_weight']:.2f}、IDK={config['boundary_idk_weight']:.2f}。

## 14. 候选簇中心更新

困难区域标签扩散结束后，使用完整子簇成员重新估计全局凝聚阶段使用的几何medoid。

## 15. 未匹配簇诊断

- 未匹配预测簇数量：{scale['unmatched_predicted_cluster_count']}
- 未匹配预测簇流线总数：{scale['unmatched_predicted_streamline_count']:,}
- 未匹配预测簇占全脑比例：{scale['unmatched_predicted_streamline_ratio']:.4%}

## 16. 束分裂诊断

| Bundle | 非空预测簇数 | 最大单簇召回率 | 前3簇累计召回率 |
| --- | ---: | ---: | ---: |
{chr(10).join(fragmentation_lines)}

## 17. 修订后指标

| Dice | ARI | NMI | Purity | Precision | Recall | Jaccard | 算法时间/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| {metrics['dice']:.4f} | {metrics['ari']:.4f} | {metrics['nmi']:.4f} | {metrics['purity']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['jaccard']:.4f} | {timing['total_algorithm_time']:.3f} |

旧结果仅作为历史记录，不属于本次正式比较。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run QB-HardIDK-Agglo on sub-1148 only")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config_subject_1148.json")))
    parser.add_argument("--allow-existing-output", action="store_true")
    return parser.parse_args()


def run(config: dict[str, Any], output_dir: Path, logger: logging.Logger) -> None:
    wall_started = time.perf_counter()
    timing: dict[str, float] = {}
    memory = MemoryTracker()
    environment = collect_environment()
    save_json(output_dir / "environment.json", environment)
    logger.info("Environment: %s", json.dumps(environment, ensure_ascii=False))
    qb_mdf_points = int(config.get("qb_mdf_points", 12))
    if qb_mdf_points != 12:
        raise ValueError(
            "Current implementation supports only QuickBundles MDF_12points; "
            f"received qb_mdf_points={qb_mdf_points}"
        )
    boundary_weight_sum = float(config["boundary_mdf_weight"]) + float(config["boundary_idk_weight"])
    if not math.isclose(boundary_weight_sum, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("Boundary MDF and IDK weights must sum to one")
    logger.info("QuickBundles metric = MDF_12points; input order will be shuffled with seed %d",
                int(config["random_state"]))
    whole_brain_path, ground_truth_path = locate_subject_data(config, logger)
    header = read_trk_header(whole_brain_path)
    source_count = int(header["count"])

    raw_streamlines, timing["data_loading_time"] = load_subject_streamlines(whole_brain_path)
    rss_after_loading = memory.checkpoint("after_loading")
    logger.info("Loaded %d streamlines in %.3f s", len(raw_streamlines), timing["data_loading_time"])
    streamlines, original_indices, invalid_indices, timing["preprocessing_time"] = preprocess_streamlines(
        raw_streamlines, int(config["resample_points"])
    )
    del raw_streamlines
    total = len(streamlines)
    if len(streamlines) != len(original_indices) or not np.isfinite(streamlines).all():
        raise AssertionError("Preprocessing assertions failed")
    np.save(output_dir / "invalid_streamline_indices.npy", invalid_indices)
    logger.info("Preprocessed %d valid streamlines; %d invalid", total, len(invalid_indices))

    algorithm_started = time.perf_counter()
    (clusters, mapped_members, quickbundles_labels, qb_permutation,
     timing["quickbundles_time"]) = run_quickbundles_microclustering(
        streamlines=streamlines,
        threshold=float(config["qb_threshold"]),
        random_state=int(config["random_state"]),
        metric_name="MDF_12points",
    )
    inverse_permutation = np.empty_like(qb_permutation)
    inverse_permutation[qb_permutation] = np.arange(len(qb_permutation))
    np.save(output_dir / "quickbundles_input_permutation.npy", qb_permutation)
    np.save(output_dir / "quickbundles_inverse_permutation.npy", inverse_permutation)
    save_json(output_dir / "quickbundles_input_order.json", {
        "input_was_shuffled": True,
        "random_state": int(config["random_state"]),
        "permutation_file": "quickbundles_input_permutation.npy",
        "inverse_permutation_file": "quickbundles_inverse_permutation.npy",
        "original_streamline_array_was_reordered": False,
        "cluster_members_were_mapped_back": True,
        "quickbundles_metric": "MDF_12points",
    })
    np.save(output_dir / "quickbundles_microcluster_labels.npy", quickbundles_labels)
    rss_after_quickbundles = memory.checkpoint("after_quickbundles")
    logger.info("QuickBundles produced %d microclusters in %.3f s", len(clusters), timing["quickbundles_time"])
    microclusters, timing["microcluster_statistics_time"] = compute_microcluster_statistics(
        clusters, mapped_members, streamlines, int(config["radius_sample_max"]), int(config["random_state"]),
        int(config["distance_batch_size"]),
    )
    covered = np.concatenate([cluster.members for cluster in microclusters])
    quickbundles_partition_valid = bool(
        len(covered) == total and np.array_equal(np.sort(covered), np.arange(total))
    )
    quickbundles_permutation_is_bijective = bool(
        len(np.unique(qb_permutation)) == total and
        np.array_equal(np.sort(qb_permutation), np.arange(total))
    )
    if not quickbundles_partition_valid or not quickbundles_permutation_is_bijective:
        raise AssertionError("QuickBundles microclusters are not an exact partition")
    timing["complexity_scoring_time"] = compute_complexity_scores(microclusters)
    neighbor_rows, timing["microcluster_neighbor_time"] = compute_microcluster_neighbor_graph(
        microclusters, int(config["neighbor_count"])
    )
    timing["ambiguity_scoring_time"] = compute_ambiguity_scores(microclusters)
    core_ids, difficulty_time = rank_microcluster_difficulty(
        microclusters, float(config["hard_ratio"]),
        float(config["difficulty_complexity_weight"]), float(config["difficulty_ambiguity_weight"]),
    )
    timing["difficulty_scoring_time"] = difficulty_time
    regions, timing["hard_region_construction_time"] = build_disjoint_hard_regions(microclusters, core_ids)
    hard_indices = np.sort(np.concatenate([region.members for region in regions]))
    hard_regions_disjoint = bool(len(np.unique(hard_indices)) == len(hard_indices))
    if not hard_regions_disjoint:
        raise AssertionError("Hard regions are not disjoint")
    np.save(output_dir / "hard_streamline_indices.npy", hard_indices)
    logger.info("Built %d disjoint hard regions containing %d streamlines", len(regions), len(hard_indices))

    easy_candidates, easy_time = build_easy_candidates(microclusters, streamlines, config)
    (refined_candidates, local_timing, representative_rows, mapper_rows, local_rows,
     boundary_scaler_rows, boundary_indices, clusterers) = (
        process_hard_regions(
            regions, microclusters, quickbundles_labels, streamlines, config, len(easy_candidates),
            logger, memory,
        )
    )
    timing.update(local_timing)
    timing["candidate_cluster_construction_time"] += easy_time
    np.save(output_dir / "boundary_streamline_indices.npy", boundary_indices)
    candidates = easy_candidates + refined_candidates
    validate_candidate_partition(candidates, total)
    candidate_members = np.concatenate([candidate.members for candidate in candidates])
    candidate_partition_valid = bool(
        len(candidate_members) == total and
        np.array_equal(np.sort(candidate_members), np.arange(total))
    )
    if len(candidates) < int(config["k_final"]):
        raise RuntimeError(
            f"Candidate count {len(candidates)} is below K={config['k_final']}; "
            "automatic local-K expansion is required before formal evaluation"
        )
    distances, distance_scalers, timing["global_distance_matrix_time"] = compute_candidate_pairwise_distances(
        candidates, config
    )
    groups, merge_history, timing["global_merge_time"] = weighted_agglomerative_merge(
        candidates, distances, int(config["k_final"])
    )
    predicted, timing["final_label_mapping_time"] = map_final_labels_to_streamlines(groups, candidates, total)
    timing["total_algorithm_time"] = time.perf_counter() - algorithm_started
    if len(predicted) != total or predicted.min() != 0 or predicted.max() != int(config["k_final"]) - 1:
        raise AssertionError("Final label range assertion failed")
    if len(np.unique(predicted)) != int(config["k_final"]) or not np.isfinite(predicted).all():
        raise AssertionError("Final cluster-count assertion failed")
    final_partition_valid = bool(
        len(predicted) == total and np.isfinite(predicted).all() and
        np.array_equal(np.unique(predicted), np.arange(int(config["k_final"])))
    )
    assertion_results = {
        "preprocessing_valid": bool(
            len(streamlines) == len(original_indices) and np.isfinite(streamlines).all()
        ),
        "quickbundles_input_was_shuffled": bool(
            not np.array_equal(qb_permutation, np.arange(total))
        ),
        "quickbundles_permutation_is_bijective": quickbundles_permutation_is_bijective,
        "quickbundles_members_mapped_to_internal_indices": quickbundles_partition_valid,
        "quickbundles_partition_valid": quickbundles_partition_valid,
        "hard_regions_disjoint": hard_regions_disjoint,
        "each_region_mapper_fit_once": bool(
            all(row["fit_call_count"] == 1 for row in mapper_rows)
        ),
        "boundary_basis_consistent": bool(
            all(row["basis_consistency_passed"] for row in mapper_rows)
        ),
        "candidate_partition_valid": candidate_partition_valid,
        "final_partition_valid": final_partition_valid,
        "true_labels_loaded_only_after_clustering": True,
    }
    assertion_results["all_required_assertions_passed"] = bool(all(assertion_results.values()))
    if not assertion_results["all_required_assertions_passed"]:
        save_json(output_dir / "assertions.json", assertion_results)
        failed_names = [name for name, passed in assertion_results.items() if not passed]
        raise AssertionError(f"Dynamic assertions failed: {failed_names}")
    np.save(output_dir / "predicted_labels_k36.npy", predicted)
    full_predicted_labels = np.full(source_count, -1, dtype=np.int32)
    full_predicted_labels[original_indices] = predicted
    np.save(output_dir / "predicted_labels_k36_full_order.npy", full_predicted_labels)
    rss_after_global_merge = memory.checkpoint("after_global_merge")
    logger.info("Clustering complete with exactly %d clusters; ground truth has not yet been loaded", len(groups))

    evaluation_started = time.perf_counter()
    true_labels, class_names, ground_truth_total = load_subject_ground_truth(ground_truth_path, original_indices)
    if len(true_labels) != len(predicted):
        raise AssertionError("Ground-truth and prediction lengths differ")
    (metrics, per_bundle, matrix_rows, cluster_best_rows, bundle_best_rows,
     unmatched_rows, fragmentation_rows, mixing_rows) = evaluate_final_clustering(
        true_labels, predicted, class_names
    )
    timing["evaluation_time"] = time.perf_counter() - evaluation_started
    logger.info("Evaluation complete: Dice=%.6f ARI=%.6f NMI=%.6f", metrics["dice"], metrics["ari"], metrics["nmi"])

    representative_count = len(representative_rows)
    final_cluster_sizes = np.bincount(predicted, minlength=int(config["k_final"]))
    unmatched_streamline_count = sum(int(row["cluster_size"]) for row in unmatched_rows)
    scale = {
        "total_streamlines": total,
        "total_input_streamlines": source_count,
        "valid_streamlines": total,
        "invalid_streamlines": len(invalid_indices),
        "ground_truth_streamlines": ground_truth_total,
        "quickbundles_microcluster_count": len(microclusters),
        "hard_core_microcluster_count": len(core_ids),
        "hard_neighbor_microcluster_count": sum(cluster.is_hard_neighbor for cluster in microclusters),
        "hard_region_microcluster_count": sum(cluster.region_id is not None for cluster in microclusters),
        "hard_region_count": len(regions),
        "hard_region_streamline_count": len(hard_indices),
        "hard_region_streamline_ratio": len(hard_indices) / total,
        "representative_streamline_count": representative_count,
        "representative_streamline_ratio": representative_count / total,
        "boundary_streamline_count": len(boundary_indices),
        "boundary_streamline_ratio": len(boundary_indices) / total,
        "idk_mapper_count": len(mapper_rows),
        "total_idk_fit_point_count": sum(int(row["fit_point_count"]) for row in mapper_rows),
        "easy_candidate_count": len(easy_candidates),
        "refined_candidate_count": len(refined_candidates),
        "candidate_cluster_count_before_merge": len(candidates),
        "final_cluster_count": len(groups),
        "final_cluster_size_min": int(final_cluster_sizes.min()),
        "final_cluster_size_median": float(np.median(final_cluster_sizes)),
        "final_cluster_size_max": int(final_cluster_sizes.max()),
        "final_cluster_size_max_ratio": float(final_cluster_sizes.max() / total),
        "unmatched_predicted_cluster_count": len(unmatched_rows),
        "unmatched_predicted_streamline_count": unmatched_streamline_count,
        "unmatched_predicted_streamline_ratio": unmatched_streamline_count / total,
    }
    rss_after_idk = max((row["rss_mb"] for row in memory.rows if str(row["stage"]).startswith("after_idk")), default=0.0)
    memory_summary = {
        "rss_mb_after_loading": rss_after_loading,
        "rss_mb_after_quickbundles": rss_after_quickbundles,
        "rss_mb_after_idk": rss_after_idk,
        "rss_mb_after_global_merge": rss_after_global_merge,
        "peak_memory_mb": memory.peak_mb,
        "peak_definition": "maximum process RSS observed at explicit stage checkpoints",
    }
    timing["total_wall_time"] = time.perf_counter() - wall_started

    serialization_started = time.perf_counter()
    write_csv(output_dir / "runtime_breakdown.csv", [
        {"stage": name, "seconds": value} for name, value in timing.items()
    ])
    write_csv(output_dir / "memory_statistics.csv", memory.rows + [
        {"stage": key, "rss_mb": value} for key, value in memory_summary.items() if isinstance(value, (int, float))
    ])
    rows = microcluster_rows(microclusters)
    write_csv(output_dir / "microcluster_statistics.csv", rows)
    write_csv(output_dir / "difficulty_ranking.csv", sorted(rows, key=lambda row: row["difficulty_rank"]))
    write_csv(output_dir / "microcluster_neighbors.csv", neighbor_rows)
    write_csv(output_dir / "hard_region_statistics.csv", [{
        "region_id": region.region_id,
        "core_microcluster_ids": index_text(region.core_ids),
        "neighbor_microcluster_ids": index_text(region.neighbor_ids),
        "all_microcluster_ids": index_text(region.microcluster_ids),
        "microcluster_count": len(region.microcluster_ids),
        "streamline_count": len(region.members),
        "streamline_ratio": len(region.members) / total,
    } for region in regions])
    write_csv(output_dir / "representative_streamlines.csv", representative_rows)
    write_csv(output_dir / "idk_mapper_statistics.csv", mapper_rows)
    write_csv(output_dir / "local_subcluster_statistics.csv", local_rows)
    write_csv(output_dir / "boundary_distance_scalers.csv", boundary_scaler_rows)
    write_csv(output_dir / "candidate_cluster_statistics.csv", candidate_rows(candidates))
    write_csv(output_dir / "global_merge_history.csv", merge_history)
    write_csv(output_dir / "cluster_bundle_dice_matrix.csv", matrix_rows)
    write_csv(output_dir / "cluster_best_bundle_similarity.csv", cluster_best_rows)
    write_csv(output_dir / "bundle_best_cluster_similarity.csv", bundle_best_rows)
    write_csv(output_dir / "bundle_level_metrics.csv", per_bundle)
    write_csv(output_dir / "unmatched_predicted_clusters.csv", unmatched_rows)
    write_csv(output_dir / "bundle_fragmentation_statistics.csv", fragmentation_rows)
    write_csv(output_dir / "predicted_cluster_mixing_statistics.csv", mixing_rows)
    np.savez_compressed(output_dir / "microcluster_members.npz", **{
        f"microcluster_{cluster.microcluster_id}": cluster.members for cluster in microclusters
    })
    save_json(output_dir / "candidate_distance_scalers.json", distance_scalers)
    save_json(output_dir / "subject_1148_metrics.json", metrics)
    save_json(output_dir / "assertions.json", {"status": "passed", **assertion_results})
    summary = {
        "subject": "sub-1148",
        "method": METHOD_NAME,
        **scale,
        **metrics,
        "runtime_seconds": timing["total_algorithm_time"],
        "total_wall_time_seconds": timing["total_wall_time"],
        "rss_mb": memory.rss_mb(),
        "peak_memory_mb": memory.peak_mb,
        "local_clusterer": ";".join(clusterers),
    }
    write_csv(output_dir / "subject_1148_summary.csv", [summary])
    report = generate_markdown_report(
        config, metrics, scale, timing, memory, microclusters, regions, mapper_rows,
        candidates, per_bundle, clusterers,
    ) + generate_order_fixed_report_sections(
        config, metrics, scale, assertion_results, fragmentation_rows, timing
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    timing["result_serialization_time"] = time.perf_counter() - serialization_started
    timing["total_wall_time"] = time.perf_counter() - wall_started
    summary["total_wall_time_seconds"] = timing["total_wall_time"]
    summary["rss_mb"] = memory.rss_mb()
    summary["peak_memory_mb"] = memory.peak_mb
    write_csv(output_dir / "subject_1148_summary.csv", [summary])
    report = generate_markdown_report(
        config, metrics, scale, timing, memory, microclusters, regions, mapper_rows,
        candidates, per_bundle, clusterers,
    ) + generate_order_fixed_report_sections(
        config, metrics, scale, assertion_results, fragmentation_rows, timing
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    write_csv(output_dir / "runtime_breakdown.csv", [
        {"stage": name, "seconds": value} for name, value in timing.items()
    ])
    save_json(output_dir / "completed.json", {
        "status": "completed",
        "method": METHOD_NAME,
        "subject": "sub-1148",
        "metrics": metrics,
        "scale": scale,
        "timing": timing,
        "memory": memory_summary,
        "output_dir": str(output_dir),
    })
    logger.info("All outputs and report.md saved to %s", output_dir)


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("subject") != "sub-1148":
        raise ValueError("This experiment is restricted to sub-1148")
    output_dir = Path(config["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()) and not args.allow_existing_output:
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "config.json", config)
    logger = setup_logger(output_dir)
    try:
        run(config, output_dir, logger)
    except Exception as error:
        failure = {
            "status": "failed",
            "method": METHOD_NAME,
            "subject": "sub-1148",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        save_json(output_dir / "failed.json", failure)
        logger.exception("Experiment failed: %s", error)
        raise


if __name__ == "__main__":
    main()
