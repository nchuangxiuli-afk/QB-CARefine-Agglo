import json

from common import task_complete
from config import QB_HARDIDK, RESULT_ROOT
from run_ablation import jobs, select_subjects


def main():
    expected = jobs(select_subjects())
    valid = []
    failed = []
    missing_metrics = []
    for kind, name, subject, raw_change in expected:
        change = dict(raw_change)
        cfg = dict(QB_HARDIDK)
        variant = change.pop("variant", None)
        cfg.update(change)
        out = RESULT_ROOT / "ablation" / kind / name.replace("=", "_") / subject
        meta = {
            "method": "qb_hardidk_ablation",
            "subject": subject,
            "experiment": name,
            "variant": variant,
            "algorithm_config": cfg,
        }
        if task_complete(out, meta):
            valid.append((kind, name, subject))
        if (out / "failed.json").exists():
            failed.append((kind, name, subject))
        for k in (20, 50):
            if not (out / f"metrics_K{k}.json").exists():
                missing_metrics.append((kind, name, subject, k))
        # K=100 is only required where the cached candidate count supports it.
        core = out / "core" / "candidate_cluster_statistics.csv"
        if core.exists():
            with core.open(encoding="utf-8-sig") as handle:
                candidate_count = max(sum(1 for _ in handle) - 1, 0)
            if candidate_count >= 100 and not (out / "metrics_K100.json").exists():
                missing_metrics.append((kind, name, subject, 100))
    result = {
        "expected_jobs": len(expected),
        "valid_current_config_jobs": len(valid),
        "failed_jobs": len(failed),
        "missing_required_metrics": len(missing_metrics),
        "status": "passed" if len(valid) == len(expected) and not failed and not missing_metrics else "failed",
    }
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
