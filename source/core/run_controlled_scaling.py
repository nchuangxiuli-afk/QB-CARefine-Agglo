from __future__ import annotations

import argparse
import json
from functools import partial

import numpy as np
import pandas as pd

import run_qb_hardidk_agglo as base
from common import parallel_map, run_guarded
from config import QB_HARDIDK
from paper_suite_common import RESULT_ROOT, collect_metric_rows, write_json
from prepare_scaling_data import (
    FRACTIONS,
    OUT_ROOT,
    SCALE_DATA_ROOT,
    SUBJECTS,
    pseudo_id,
)


def jobs() -> list[tuple[str, float]]:
    return [(subject, fraction) for subject in SUBJECTS for fraction in FRACTIONS]


def execute(
    job: tuple[str, float], args: argparse.Namespace
) -> dict[str, object]:
    subject, fraction = job
    pid = pseudo_id(subject, fraction)
    algorithm_config = dict(QB_HARDIDK)
    algorithm_config["k_final"] = 40
    base.DATA_ROOT = SCALE_DATA_ROOT
    base.K_VALUES = [40]
    out = OUT_ROOT / "subjects" / pid
    meta = {
        "method": "QB-HardIDK-Agglo",
        "experiment": "controlled_scaling",
        "source_subject": subject,
        "fraction": fraction,
        "subject": pid,
        "algorithm_config": algorithm_config,
        "k_values": [40],
    }
    result = run_guarded(
        base.worker, pid, out, meta, resume=args.resume, overwrite=args.overwrite
    )
    return {"source_subject": subject, "fraction": fraction, **result}


def aggregate() -> None:
    data = collect_metric_rows(OUT_ROOT / "subjects")
    metadata: dict[str, dict[str, object]] = {}
    for path in (SCALE_DATA_ROOT / "metadata").glob("*.json"):
        metadata[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    if len(data):
        data["source_subject"] = data["subject_id"].map(
            lambda value: metadata[value]["source_subject"]
        )
        data["fraction"] = data["subject_id"].map(
            lambda value: metadata[value]["fraction"]
        )
        data["sample_count"] = data["subject_id"].map(
            lambda value: metadata[value]["sample_count"]
        )
        data = data.sort_values(["source_subject", "fraction"])
    data.to_csv(OUT_ROOT / "scaling_subject_metrics.csv", index=False)
    slopes = []
    if len(data):
        for subject, block in data.groupby("source_subject"):
            valid = block[
                (block["sample_count"].astype(float) > 0)
                & (block["wall_seconds"].astype(float) > 0)
            ]
            slope, intercept = np.polyfit(
                np.log(valid["sample_count"].astype(float)),
                np.log(valid["wall_seconds"].astype(float)),
                1,
            )
            slopes.append(
                {
                    "source_subject": subject,
                    "empirical_time_exponent": float(slope),
                    "log_intercept": float(intercept),
                    "n_levels": len(valid),
                }
            )
    pd.DataFrame(slopes).to_csv(
        OUT_ROOT / "empirical_time_complexity.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUT_ROOT / "experiment_design.json",
        {
            "experiment": "controlled scaling",
            "source_subjects": SUBJECTS,
            "fractions": FRACTIONS,
            "workers": args.workers,
            "job_count": len(jobs()),
            "K": 40,
        },
    )
    if args.dry_run:
        print(f"jobs={len(jobs())} workers={args.workers}")
        return
    results = parallel_map(partial(execute, args=args), jobs(), args.workers)
    aggregate()
    failed = [row for row in results if row.get("status") == "failed"]
    write_json(
        OUT_ROOT / "run_status.json",
        {
            "status": "finished" if not failed else "finished_with_failures",
            "job_count": len(results),
            "failure_count": len(failed),
            "failures": failed,
        },
    )


if __name__ == "__main__":
    main()
