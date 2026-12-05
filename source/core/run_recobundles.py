from __future__ import annotations
import argparse, json, os, time
from functools import lru_cache, partial
from pathlib import Path
import numpy as np
from dipy.segment.bundles import RecoBundles
from dipy.align.streamlinear import whole_brain_slr
from dipy.segment.clustering import QuickBundles
from dipy.tracking.distances import bundles_distances_mdf
from dipy.tracking.streamline import set_number_of_points
from dipy.tracking.streamline import transform_streamlines
from nibabel.streamlines.array_sequence import ArraySequence
from config import DATA_ROOT, RESULT_ROOT, CACHE_ROOT, RECOBUNDLES, WORKERS
from common import add_batch_args, atomic_json, iter_trk, parallel_map, read_subjects, run_guarded

@lru_cache(maxsize=1)
def reference_models():
    ref=(RESULT_ROOT/"recobundles_reference_subject.txt").read_text().strip()
    z=np.load(DATA_ROOT/"labels"/f"{ref}__labels.npz",allow_pickle=False)
    counts=z["counts"].astype(int); names=z["class_names"].astype(str)
    streams=ArraySequence(iter_trk(DATA_ROOT/f"{ref}__full_brain.trk"))
    CACHE_ROOT.mkdir(parents=True,exist_ok=True);tag=str(RECOBUNDLES["model_clust_thr"]).replace(".","p");cache=CACHE_ROOT/f"recobundles_models_{ref}_thr{tag}.npz"
    models=[]
    if cache.exists():
        with np.load(cache) as z:models=[ArraySequence(z[f"bundle_{i}"]) for i in range(len(counts))]
    else:
        start=0
        for count in counts:
            bundle=ArraySequence(streams[start:start+int(count)]);start+=int(count)
            if len(bundle):
                clustered=QuickBundles(threshold=RECOBUNDLES["model_clust_thr"],metric="MDF_12points").cluster(bundle)
                bundle=ArraySequence([np.asarray(x,dtype=np.float32) for x in clustered.centroids])
            models.append(bundle)
        # Each process can reach this branch before the first cache writer
        # finishes.  Use a process-specific temporary file so concurrent
        # workers cannot truncate or replace one another's archive.
        tmp=cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
        with tmp.open("wb") as f:np.savez_compressed(f,**{f"bundle_{i}":np.asarray(bundle) for i,bundle in enumerate(models)})
        if not cache.exists():
            tmp.replace(cache)
        else:
            tmp.unlink(missing_ok=True)
    return ref,names,models,streams

def centroids(bundle, threshold, points):
    clusters=QuickBundles(threshold=threshold,metric="MDF_12points").cluster(bundle)
    return ArraySequence([set_number_of_points(x,points) for x in clusters.centroids])

def worker(subject,out,cfg):
    started=time.perf_counter(); ref,names,models,reference_streams=reference_models()
    target=ArraySequence(iter_trk(DATA_ROOT/f"{subject}__full_brain.trk"))
    slr_matrix=None
    if RECOBUNDLES.get("global_slr",False):
        affine_path=out/"global_slr_affine.npy"
        if affine_path.exists():
            slr_matrix=np.load(affine_path);target=ArraySequence(transform_streamlines(target,slr_matrix))
        else:
            target,slr_matrix,_,_=whole_brain_slr(reference_streams,target,x0="affine",verbose=False,
                select_random=int(RECOBUNDLES["slr_select_random"]),rng=np.random.default_rng(RECOBUNDLES["random_seed"]))
            np.save(affine_path,slr_matrix)
    p=RECOBUNDLES; rb=RecoBundles(target,greater_than=p["greater_than"],less_than=p["less_than"],
        clust_thr=p["cluster_threshold"],nb_pts=p["nb_points"],rng=np.random.default_rng(p["random_seed"]),verbose=False)
    labels=np.full(len(target),-1,dtype=np.int32); best=np.full(len(target),np.inf,dtype=np.float32)
    recognized_rows=[]
    for class_id,model in enumerate(models):
        if not len(model): continue
        _,idx=rb.recognize(model,p["model_clust_thr"],reduction_thr=p["reduction_thr"],
            slr=p["slr"],num_threads=p["num_threads"],pruning_thr=p["pruning_thr"])
        idx=np.asarray(idx,dtype=np.int64)
        if len(idx):
            reps=centroids(model,p["model_clust_thr"],p["nb_points"])
            found=ArraySequence([set_number_of_points(target[i],p["nb_points"]) for i in idx])
            distance=np.empty(len(found),dtype=np.float32)
            for start in range(0,len(found),4096):
                stop=min(start+4096,len(found));distance[start:stop]=bundles_distances_mdf(found[start:stop],reps).min(axis=1)
            improved=distance<best[idx]; selected=idx[improved]
            labels[selected]=class_id; best[selected]=distance[improved]
        recognized_rows.append({"bundle":str(names[class_id]),"recognized":int((labels==class_id).sum())})
        atomic_json(out/"progress.json",{"completed_bundles":class_id+1,"total_bundles":len(models),
            "last_bundle":str(names[class_id]),"recognized_so_far":int((labels>=0).sum()),
            "unrecognized_so_far":int((labels<0).sum())})
    np.save(out/"predicted_labels.npy",labels); np.save(out/"recognition_distance.npy",best)
    atomic_json(out/"recognition_summary.json",{"reference_subject":ref,"bundle_names":names.tolist(),
        "unrecognized_count":int((labels<0).sum()),"unrecognized_ratio":float((labels<0).mean()),"bundles":recognized_rows})
    return {"reference_subject":ref,"runtime_seconds":time.perf_counter()-started,
            "unrecognized_ratio":float((labels<0).mean())}

def run_one(subject,args):
    out=RESULT_ROOT/"comparison"/"recobundles_fixed_reference"/subject
    cfg={"method":"recobundles","subject":subject,"reference_subject":(RESULT_ROOT/"recobundles_reference_subject.txt").read_text().strip(),**RECOBUNDLES}
    return run_guarded(worker,subject,out,cfg,args.resume,args.overwrite)

def main():
    p=add_batch_args(argparse.ArgumentParser()); p.set_defaults(workers=WORKERS["recobundles"]); a=p.parse_args()
    subjects=read_subjects(RESULT_ROOT/"subjects_manifest.csv",a.subjects)
    ref=(RESULT_ROOT/"recobundles_reference_subject.txt").read_text().strip(); subjects=[s for s in subjects if s!=ref]
    if a.dry_run: print(json.dumps({"subjects":subjects,"reference":ref,"workers":a.workers},indent=2)); return
    print(parallel_map(partial(run_one,args=a),subjects,a.workers))
if __name__=="__main__": main()
