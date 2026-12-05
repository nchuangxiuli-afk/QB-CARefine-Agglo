from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from nibabel.streamlines import Tractogram, load, save
from nibabel.streamlines.array_sequence import ArraySequence

from paper_suite_common import DATA_ROOT, RESULT_ROOT, write_json

OUT_ROOT = RESULT_ROOT / "05_controlled_scaling"
SCALE_DATA_ROOT = OUT_ROOT / "scaled_data"
SUBJECTS = ["sub-1033", "sub-1087", "sub-1109"]
FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
SAMPLING_SEED = 1110


def pseudo_id(subject: str, fraction: float) -> str:
    return f"{subject}_f{int(round(fraction * 100)):03d}"


def prepare_subject(subject: str) -> dict[str, object]:
    src_trk = DATA_ROOT / f"{subject}__full_brain.trk"
    src_labels = DATA_ROOT / "labels" / f"{subject}__labels.npz"
    with np.load(src_labels, allow_pickle=False) as stored:
        class_names = stored["class_names"].astype(str)
        counts = stored["counts"].astype(np.int64)
    total = int(counts.sum())
    boundaries = np.cumsum(counts)
    made: list[dict[str, object]] = []
    for fraction in FRACTIONS:
        pid = pseudo_id(subject, fraction)
        dst_trk = SCALE_DATA_ROOT / f"{pid}__full_brain.trk"
        dst_labels = SCALE_DATA_ROOT / "labels" / f"{pid}__labels.npz"
        metadata_path = SCALE_DATA_ROOT / "metadata" / f"{pid}.json"
        if dst_trk.exists() and dst_labels.exists() and metadata_path.exists():
            made.append({"pseudo_subject": pid, "status": "existing"})
            continue
        dst_trk.parent.mkdir(parents=True, exist_ok=True)
        dst_labels.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        if fraction == 1.0:
            if not dst_trk.exists():
                os.symlink(src_trk, dst_trk)
            if not dst_labels.exists():
                os.symlink(src_labels, dst_labels)
            sample_count = total
        else:
            sample_count = max(1, int(round(total * fraction)))
            numeric_subject = int(subject.split("-")[-1])
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [SAMPLING_SEED, numeric_subject, int(round(fraction * 100))]
                )
            )
            selected_indices = np.sort(
                rng.choice(total, size=sample_count, replace=False)
            )
            selected_mask = np.zeros(total, dtype=bool)
            selected_mask[selected_indices] = True
            source = load(str(src_trk), lazy_load=True)
            selected_streamlines = ArraySequence()
            for index, streamline in enumerate(source.tractogram.streamlines):
                if selected_mask[index]:
                    selected_streamlines.append(
                        np.asarray(streamline, dtype=np.float32)
                    )
            if len(selected_streamlines) != sample_count:
                raise RuntimeError(
                    f"{subject}: selected {len(selected_streamlines)} != {sample_count}"
                )
            tractogram = Tractogram(
                selected_streamlines, affine_to_rasmm=np.eye(4)
            )
            save(tractogram, str(dst_trk), header=source.header)
            sampled_classes = np.searchsorted(
                boundaries, selected_indices, side="right"
            )
            sampled_counts = np.bincount(
                sampled_classes, minlength=len(class_names)
            ).astype(np.int64)
            keep = sampled_counts > 0
            np.savez_compressed(
                dst_labels,
                class_names=class_names[keep],
                counts=sampled_counts[keep],
            )
        write_json(
            metadata_path,
            {
                "pseudo_subject": pid,
                "source_subject": subject,
                "fraction": fraction,
                "sample_count": sample_count,
                "source_count": total,
                "sampling": "uniform without replacement; selected indices sorted to preserve label-block order",
                "sampling_seed": SAMPLING_SEED,
                "ground_truth_used_for_sampling": False,
            },
        )
        made.append(
            {
                "pseudo_subject": pid,
                "status": "prepared",
                "sample_count": sample_count,
            }
        )
    return {"subject": subject, "outputs": made}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(prepare_subject, subject): subject for subject in SUBJECTS}
        for future in as_completed(futures):
            results.append(future.result())
    write_json(
        OUT_ROOT / "scaled_data_preparation_status.json",
        {
            "status": "finished",
            "workers": args.workers,
            "subjects": SUBJECTS,
            "fractions": FRACTIONS,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
