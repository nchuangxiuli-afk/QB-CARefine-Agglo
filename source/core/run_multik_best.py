from __future__ import annotations

import argparse
from functools import partial

import pandas as pd

import run_qb_hardidk_agglo as base
from common import parallel_map, run_guarded
from config import QB_HARDIDK
from paper_suite_common import (
    DATA_ROOT,
    RESULT_ROOT,
    collect_metric_rows,
    common_subjects,
    write_json,
)

OUT_ROOT = RESULT_ROOT / "03_best_parameter_multiK"
K_VALUES = [10, 20, 30, 40, 50, 100]


def execute(subject: str, args: argparse.Namespace) -> dict[str, object]:
    algorithm_config = dict(QB_HARDIDK)
    algorithm_config["k_final"] = min(K_VALUES)
    base.DATA_ROOT = DATA_ROOT
    base.K_VALUES = K_VALUES
    out = OUT_ROOT / "subjects" / subject
    meta = {
        "method": "QB-HardIDK-Agglo",
        "experiment": "best_parameter_multiK",
        "subject": subject,
        "algorithm_config": algorithm_config,
        "k_values": K_VALUES,
    }
    return run_guarded(
        base.worker, subject, out, meta, resume=args.resume, overwrite=args.overwrite
    )


def aggregate() -> None:
    data = collect_metric_rows(OUT_ROOT / "subjects")
    data.to_csv(OUT_ROOT / "subject_metrics_multiK.csv", index=False)
    metrics = [
        column
        for column in ("dice", "ari", "nmi", "precision", "recall", "jaccard")
        if column in data
    ]
    if len(data):
        summary = (
            data.groupby("K")[metrics]
            .agg(["mean", "std", "median", "count"])
            .reset_index()
        )
        summary.columns = [
            "_".join(str(x) for x in column if str(x))
            if isinstance(column, tuple)
            else str(column)
            for column in summary.columns
        ]
        summary.to_csv(OUT_ROOT / "aggregate_metrics_multiK.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    subjects = common_subjects()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUT_ROOT / "experiment_design.json",
        {
            "experiment": "best parameter multi-K",
            "subjects": subjects,
            "K_VALUES": K_VALUES,
            "workers": args.workers,
            "job_count": len(subjects),
        },
    )
    if args.dry_run:
        print(f"jobs={len(subjects)} workers={args.workers}")
        return
    results = parallel_map(partial(execute, args=args), subjects, args.workers)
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
