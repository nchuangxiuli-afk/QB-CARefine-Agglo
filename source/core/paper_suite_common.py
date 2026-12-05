from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SUITE_ROOT = Path("/data/hxl/QB_HardIDK_83_runs/paper_completion_5exp_w5_20260723")
SOURCE_RUN = Path(
    "/data/hxl/QB_HardIDK_83_runs/"
    "qb8_hr020_nc3_lcr060_bct020_K40_w5_20260717"
)
DATA_ROOT = Path("/data/hxl/full_brain_83")
RESULT_ROOT = SUITE_ROOT / "results"
LOG_ROOT = SUITE_ROOT / "logs"
PYTHON = Path("/opt/anaconda3/bin/python")

BEST_PARAMETERS = {
    "qb_threshold": 8.0,
    "hard_ratio": 0.20,
    "neighbor_count": 3,
    "local_cluster_ratio": 0.60,
    "boundary_confidence_threshold": 0.20,
    "k_final": 40,
    "random_state": 1110,
}

SELECTED_12 = [
    "sub-1001",
    "sub-1004",
    "sub-1107",
    "sub-1125",
    "sub-1017",
    "sub-1048",
    "sub-1015",
    "sub-1029",
    "sub-1005",
    "sub-1013",
    "sub-1055",
    "sub-1074",
]


def common_subjects() -> list[str]:
    return [
        line.strip()
        for line in (SOURCE_RUN / "results/common_test_subjects.txt").read_text().splitlines()
        if line.strip()
    ]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    tmp.replace(path)


def collect_metric_rows(root: Path, pattern: str = "metrics_K*.json") -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in root.rglob(pattern):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        runtime_path = path.parent / "runtime.json"
        wall_seconds = None
        if runtime_path.exists():
            wall_seconds = json.loads(runtime_path.read_text(encoding="utf-8")).get(
                "wall_seconds"
            )
        rows.append(
            {
                "subject_id": path.parent.name,
                "K": int(path.stem.rsplit("K", 1)[1]),
                "wall_seconds": wall_seconds,
                **metrics,
            }
        )
    return pd.DataFrame(rows)
