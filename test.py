from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from launcher_common import (
    add_execution_switches,
    controlled_environment,
    run_command,
    selected_subject_arguments,
    write_launcher_manifest,
)


ROOT = Path(__file__).resolve().parent
CORE = ROOT / "source" / "core"
QB = ROOT / "source" / "quickbundles"
DEFAULT_DATA = Path("/data/hxl/full_brain_83")
METHODS = ("qb8", "qb10", "minibatch", "recobundles", "carefine")


def main() -> None:
    parser = argparse.ArgumentParser(description="实验1：五组主体算法对比（81名测试被试）")
    add_execution_switches(parser)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    dry_run = not args.run
    subject_list = CORE / "common_test_subjects.txt"
    reference = CORE / "reference" / "run_subject_1148_qb_hardidk_agglo.py"
    env = controlled_environment(
        {
            "QBCARE_DATA_ROOT": str(args.data_root),
            "QBCARE_RUN_ROOT": str(ROOT),
            "QBCARE_CACHE_ROOT": str(args.output_dir / "cache"),
        }
    )
    commands: list[list[str]] = []

    def execute(command: list[object], extra_env: dict[str, str] | None = None) -> None:
        rendered = [str(item) for item in command]
        commands.append(rendered)
        command_env = env.copy()
        if extra_env:
            command_env.update(extra_env)
        run_command(rendered, cwd=ROOT, env=command_env, dry_run=dry_run)

    common = [
        "--data-root", args.data_root,
        "--subject-list", subject_list,
        "--reference", reference,
        "--workers", args.workers,
        *selected_subject_arguments(args.subjects, "--subject"),
        *(["--overwrite"] if args.overwrite else []),
    ]
    if "qb8" in args.methods:
        execute(
            [sys.executable, QB / "run_quickbundles_thr8_81.py", *common,
             "--output-root", args.output_dir / "quickbundles_8mm"],
            {"QB_THRESHOLD_MM": "8.0"},
        )
    if "qb10" in args.methods:
        execute(
            [sys.executable, QB / "run_quickbundles_thr8_81.py", *common,
             "--output-root", args.output_dir / "quickbundles_10mm"],
            {"QB_THRESHOLD_MM": "10.0"},
        )
    if "minibatch" in args.methods:
        execute(
            [sys.executable, CORE / "run_minibatch_kmeans_shuffled_81.py", *common,
             "--output-root", args.output_dir / "minibatch_kmeans_K40"]
        )
    if "recobundles" in args.methods:
        reco_common = [
            "--data-root", args.data_root,
            "--subject-list", subject_list,
            "--reference-code", reference,
            "--output-root", args.output_dir / "recobundles",
            "--workers", args.workers,
            *selected_subject_arguments(args.subjects, "--subject"),
            *(["--overwrite"] if args.overwrite else []),
        ]
        execute([sys.executable, CORE / "run_recobundles_shuffled_81.py", *reco_common])
    if "carefine" in args.methods:
        carefine_env = {
            "QBCARE_RESULT_ROOT": str(args.output_dir / "qb_carefine_agglo_K40")
        }
        carefine_args = [
            sys.executable,
            CORE / "run_qb_hardidk_agglo.py",
            "--workers", args.workers,
            *selected_subject_arguments(args.subjects, "--subjects"),
            *(["--overwrite"] if args.overwrite else ["--resume"]),
        ]
        execute(carefine_args, carefine_env)

    if not args.skip_summary:
        execute(
            [sys.executable, ROOT / "aggregate_experiment.py",
             "--input-root", args.output_dir,
             "--output-dir", args.output_dir / "summary"]
        )
    write_launcher_manifest(
        args.output_dir,
        experiment="01_main_method_comparison_common81",
        commands=commands,
        settings={
            "data_root": str(args.data_root),
            "workers": args.workers,
            "methods": args.methods,
            "subjects": args.subjects or "common81",
            "random_state": 1110,
            "input_order": "fixed seed-1110 permutation",
        },
        dry_run=dry_run,
    )


if __name__ == "__main__":
    main()
