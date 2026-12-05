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
    SELECTED_12,
    collect_metric_rows,
    write_json,
)

OUT_ROOT = RESULT_ROOT / "04_random_seed_stability"
SEEDS = [1110, 2024, 3407]


def jobs() -> list[tuple[int, str]]:
    return [(seed, subject) for seed in SEEDS for subject in SELECTED_12]


def execute(job: tuple[int, str], args: argparse.Namespace) -> dict[str, object]:
    seed, subject = job
    algorithm_config = dict(QB_HARDIDK)
    algorithm_config.update({"random_state": seed, "k_final": 40})
    base.DATA_ROOT = DATA_ROOT
    base.K_VALUES = [40]
    out = OUT_ROOT / f"seed_{seed}" / subject
    meta = {
        "method": "QB-HardIDK-Agglo",
        "experiment": "random_seed_stability",
        "seed": seed,
        "subject": subject,
        "algorithm_config": algorithm_config,
        "k_values": [40],
    }
    result = run_guarded(
        base.worker, subject, out, meta, resume=args.resume, overwrite=args.overwrite
    )
    return {"seed": seed, **result}


def aggregate() -> None:
    frames: list[pd.DataFrame] = []
    for seed in SEEDS:
        frame = collect_metric_rows(OUT_ROOT / f"seed_{seed}")
        if len(frame):
            frame.insert(0, "seed", seed)
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    data.to_csv(OUT_ROOT / "subject_metrics_by_seed.csv", index=False)
    metrics = [
        column
        for column in ("dice", "ari", "nmi", "precision", "recall", "jaccard")
        if column in data
    ]
    if len(data):
        data.groupby("seed")[metrics].agg(["mean", "std", "count"]).to_csv(
            OUT_ROOT / "aggregate_metrics_by_seed.csv"
        )
        stability = data.groupby("subject_id")[metrics].agg(["mean", "std", "min", "max"])
        stability.to_csv(OUT_ROOT / "within_subject_seed_stability.csv")
        pd.DataFrame(
            {
                "metric": metrics,
                "mean_within_subject_std": [
                    float(data.groupby("subject_id")[metric].std().mean())
                    for metric in metrics
                ],
                "max_within_subject_range": [
                    float(
                        (
                            data.groupby("subject_id")[metric].max()
                            - data.groupby("subject_id")[metric].min()
                        ).max()
                    )
                    for metric in metrics
                ],
            }
        ).to_csv(OUT_ROOT / "seed_stability_summary.csv", index=False)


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
            "experiment": "random seed stability",
            "subjects": SELECTED_12,
            "seeds": SEEDS,
            "workers": args.workers,
            "job_count": len(jobs()),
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
