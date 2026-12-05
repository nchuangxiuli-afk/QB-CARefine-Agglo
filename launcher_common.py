from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def controlled_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update({name: "1" for name in THREAD_VARS})
    if extra:
        env.update({str(key): str(value) for key, value in extra.items()})
    return env


def run_command(
    command: Iterable[object],
    *,
    cwd: Path,
    env: dict[str, str],
    dry_run: bool,
) -> None:
    command = [str(part) for part in command]
    print("\n$ " + " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=cwd, env=env, check=True)


def write_launcher_manifest(
    output_dir: Path,
    *,
    experiment: str,
    commands: list[list[str]],
    settings: dict[str, object],
    dry_run: bool,
) -> None:
    if dry_run:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": experiment,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "commands": commands,
        "settings": settings,
    }
    (output_dir / "launcher_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def add_execution_switches(parser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--run",
        action="store_true",
        help="真正执行实验；未指定时仅打印执行计划。",
    )
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印命令和配置，不读取数据、不运行算法。",
    )


def selected_subject_arguments(subjects: list[str] | None, flag: str) -> list[str]:
    if not subjects:
        return []
    if flag == "--subjects":
        return [flag, *subjects]
    result: list[str] = []
    for subject in subjects:
        result.extend([flag, subject])
    return result
