from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import pandas as pd

import run_qb_hardidk_agglo as base
from common import parallel_map, run_guarded
from config import QB_HARDIDK
from paper_suite_common import (
    DATA_ROOT,
    RESULT_ROOT,
    SELECTED_12,
    collect_metric_rows,
    write_json,
)


OUT_ROOT = RESULT_ROOT / "06_k40_parameter_sensitivity"
BASELINE_ROOT = RESULT_ROOT / "01_k40_component_ablation" / "subjects" / "Full"

# Full (qb_threshold=8 mm, hard_ratio=0.20) is reused from the completed K=40
# component experiment. Only the four non-baseline settings are newly executed.
CONFIGURATIONS = {
    "qb_threshold_10": {"qb_threshold": 10.0},
    "qb_threshold_12": {"qb_threshold": 12.0},
    "hard_ratio_0.10": {"hard_ratio": 0.10},
    "hard_ratio_0.30": {"hard_ratio": 0.30},
}


def jobs() -> list[tuple[str, str, dict[str, object]]]:
    return [
        (configuration, subject, change)
        for configuration, change in CONFIGURATIONS.items()
        for subject in SELECTED_12
    ]


def execute(
    job: tuple[str, str, dict[str, object]], args: argparse.Namespace
) -> dict[str, object]:
    configuration, subject, change = job
    algorithm_config = dict(QB_HARDIDK)
    algorithm_config.update(change)
    algorithm_config["k_final"] = 40
    base.DATA_ROOT = DATA_ROOT
    base.K_VALUES = [40]
    out = OUT_ROOT / "subjects" / configuration / subject
    meta = {
        "method": "QB-HardIDK-Agglo",
        "experiment": "K40_parameter_sensitivity",
        "configuration": configuration,
        "subject": subject,
        "algorithm_config": algorithm_config,
        "k_values": [40],
    }
    result = run_guarded(
        base.worker,
        subject,
        out,
        meta,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    return {"configuration": configuration, **result}


def aggregate() -> None:
    rows: list[pd.DataFrame] = []
    baseline = collect_metric_rows(BASELINE_ROOT)
    if len(baseline):
        baseline.insert(0, "configuration", "baseline_qb8_hr0.20")
        rows.append(baseline)
    for configuration in CONFIGURATIONS:
        frame = collect_metric_rows(OUT_ROOT / "subjects" / configuration)
        if len(frame):
            frame.insert(0, "configuration", configuration)
            rows.append(frame)
    data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT_ROOT / "subject_metrics_K40.csv", index=False)
    metrics = [
        column
        for column in ("dice", "ari", "nmi", "precision", "recall", "jaccard")
        if column in data
    ]
    if len(data):
        aggregate_frame = (
            data.groupby("configuration")[metrics + ["wall_seconds"]]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        aggregate_frame.columns = [
            "_".join(str(x) for x in column if str(x))
            if isinstance(column, tuple)
            else str(column)
            for column in aggregate_frame.columns
        ]
        aggregate_frame.to_csv(OUT_ROOT / "aggregate_metrics_K40.csv", index=False)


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
            "experiment": "K40 threshold and complexity-routing sensitivity",
            "subjects": SELECTED_12,
            "baseline": {
                "qb_threshold": 8.0,
                "hard_ratio": 0.20,
                "source": str(BASELINE_ROOT),
            },
            "new_configurations": CONFIGURATIONS,
            "workers": args.workers,
            "new_job_count": len(jobs()),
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

