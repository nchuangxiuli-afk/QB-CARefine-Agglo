import argparse, hashlib, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from nibabel.streamlines import load as load_tractogram

THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
os.environ.update(THREAD_ENV)

def iter_trk(path):
    """Yield original streamlines lazily from a TRK file."""
    yield from load_tractogram(str(path), lazy_load=True).streamlines

def read_trk_header(path):
    header=load_tractogram(str(path), lazy_load=True).header
    count=header.get("nb_streamlines", header.get(b"nb_streamlines", 0))
    return {"count": int(count), **{str(k):v for k,v in header.items()}}

def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)

def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()

def task_complete(out, config):
    out = Path(out)
    try:
        done = json.loads((out / "completed.json").read_text(encoding="utf-8"))
        used = json.loads((out / "config_used.json").read_text(encoding="utf-8"))
        return done.get("status") == "completed" and used.get("config_hash") == config_hash(config)
    except Exception:
        return False

def run_guarded(worker, subject, out, config, resume=False, overwrite=False):
    out = Path(out)
    if resume and task_complete(out, config): return {"subject_id": subject, "status": "skipped"}
    if out.exists() and any(out.iterdir()) and not overwrite and not resume:
        raise FileExistsError(f"Non-empty output exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    # A previous run may have completed under a different configuration.
    # Once this task is accepted for re-execution, that stale marker must no
    # longer be countable as a valid completion if the new run is interrupted
    # or fails before writing its own marker.
    if (out / "completed.json").exists():
        (out / "completed.json").unlink()
    atomic_json(out / "config_used.json", {"config_hash": config_hash(config), **config})
    started = time.time()
    try:
        result = worker(subject, out, config)
        atomic_json(out / "runtime.json", {"wall_seconds": time.time()-started})
        atomic_json(out / "completed.json", {"status":"completed", "subject_id":subject, **(result or {})})
        if (out / "failed.json").exists(): (out / "failed.json").unlink()
        return {"subject_id":subject, "status":"completed"}
    except Exception as e:
        atomic_json(out / "failed.json", {"status":"failed", "subject_id":subject, "error":str(e), "traceback":traceback.format_exc()})
        return {"subject_id":subject, "status":"failed", "error":str(e)}

def add_batch_args(parser):
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser

def read_subjects(manifest, selected=None):
    import csv
    rows=list(csv.DictReader(Path(manifest).open(encoding="utf-8-sig")))
    valid=[r["subject_id"] for r in rows if r.get("valid","").lower() in ("true","1")]
    return [s for s in valid if not selected or s in set(selected)]

def parallel_map(fn, subjects, workers):
    if workers == 1: return [fn(s) for s in subjects]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(fn,s):s for s in subjects}
        return [f.result() for f in as_completed(futures)]

def load_labels(path, indices=None):
    z=np.load(path, allow_pickle=False)
    labels=np.repeat(np.arange(len(z["class_names"]),dtype=np.int32),z["counts"].astype(int))
    return (labels if indices is None else labels[indices]), z["class_names"].astype(str)
