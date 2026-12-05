"""Batch wrapper around the pinned sub-1148 implementation; core logic is not reimplemented."""
import argparse, csv, importlib.util, json, sys
from functools import partial
from pathlib import Path
import numpy as np
from config import DATA_ROOT, RESULT_ROOT, K_VALUES, QB_HARDIDK, WORKERS
from common import add_batch_args, atomic_json, load_labels, parallel_map, read_subjects, run_guarded

ROOT=Path(__file__).resolve().parent
REF=ROOT/"reference"/"run_subject_1148_qb_hardidk_agglo.py"

def reference_module(parameterize_local_ratio=False):
    spec=importlib.util.spec_from_file_location("qb_hardidk_reference", REF)
    mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod
    if parameterize_local_ratio:
        source=REF.read_text(encoding="utf-8").replace("round(0.6 * len(region.microcluster_ids))","round(float(config.get('local_cluster_ratio', 0.6)) * len(region.microcluster_ids))")
        exec(compile(source,str(REF),"exec"),mod.__dict__)
    else: spec.loader.exec_module(mod)
    return mod

def reconstruct_groups(candidate_count, history, wanted):
    active={i:[i] for i in range(candidate_count)}
    if wanted>candidate_count: return None
    if wanted==candidate_count: return [active[i] for i in sorted(active)]
    for row in history:
        a,b,new=int(row["cluster_a"]),int(row["cluster_b"]),int(row["new_cluster_id"])
        active[new]=active.pop(a)+active.pop(b)
        if len(active)==wanted: return [active[i] for i in sorted(active)]
    return None

def worker(subject, out, cfg):
    algorithm_config=dict(cfg.get("algorithm_config",QB_HARDIDK))
    ref=reference_module("local_cluster_ratio" in algorithm_config)
    if cfg.get("variant")=="NoIDK":
        class GeometryMapper:
            def __init__(self,psi,n_iterations,random_state):
                self.psi=psi;self.n_iterations=n_iterations;self.random_state=random_state
                self.fit_call_count=0;self.transform_call_count=0;self.fit_point_count=0;self.basis_id="geometry_no_idk";self.is_fitted=False;self.centers_=[];self.radii_=[]
            @property
            def feature_dimension(self):return int(algorithm_config["resample_points"])*3
            def fit(self,points):
                points=np.asarray(points,np.float32);self.mean=points.mean(0);self.scale=np.maximum(points.std(0),1e-6);self.centers_=[self.mean[None,:]];self.radii_=[self.scale[:1]];self.fit_call_count=1;self.fit_point_count=len(points);self.is_fitted=True;return self
            def transform_streamlines(self,streamlines,batch_size=2048):
                self.transform_call_count+=1;x=(np.asarray(streamlines,np.float32)-self.mean)/self.scale;return x.reshape(len(x),-1)
        ref.FittedIDKMapper=GeometryMapper
    core=out/"core"
    core.mkdir(parents=True,exist_ok=True)
    original_preprocess=ref.preprocess_streamlines
    def capture_preprocess(*args,**kwargs):
        result=original_preprocess(*args,**kwargs)
        np.save(core/"valid_original_indices.npy",result[1]); return result
    ref.preprocess_streamlines=capture_preprocess
    original_map=ref.map_final_labels_to_streamlines
    def capture_candidates(groups,candidates,total):
        np.savez_compressed(core/"candidate_members.npz",**{
            f"candidate_{i}":c.members for i,c in enumerate(candidates)})
        return original_map(groups,candidates,total)
    ref.map_final_labels_to_streamlines=capture_candidates
    rcfg={**algorithm_config, "method":"QB_HardIDK_Agglo", "subject":subject,
          "whole_brain_path":str(DATA_ROOT/f"{subject}__full_brain.trk"),
          "ground_truth_path":str(DATA_ROOT/"labels"/f"{subject}__labels.npz"),
          "output_dir":str(core), "k_final":min(K_VALUES)}
    if not (core/"completed.json").exists() or not (core/"candidate_members.npz").exists():
        ref.run(rcfg,core,ref.setup_logger(core))
    history=list(csv.DictReader((core/"global_merge_history.csv").open(encoding="utf-8-sig")))
    with np.load(core/"candidate_members.npz") as stored:
        candidate_count=len(stored.files)
    cand_npz=core/"candidate_members.npz"
    if not cand_npz.exists():
        raise RuntimeError("candidate_members.npz hook missing; wrapper must install capture hook")
    with np.load(cand_npz) as stored:
        candidate_members=[stored[f"candidate_{i}"].copy() for i in range(candidate_count)]
    valid_idx=np.load(core/"quickbundles_input_permutation.npy")
    total=len(valid_idx)
    true,names=load_labels(DATA_ROOT/"labels"/f"{subject}__labels.npz", np.load(core/"valid_original_indices.npy"))
    status={}
    for k in K_VALUES:
        groups=reconstruct_groups(candidate_count,history,k)
        if groups is None:
            status[str(k)]="unavailable"; continue
        pred=np.full(total,-1,dtype=np.int32)
        for label,ids in enumerate(groups):
            for i in ids: pred[candidate_members[i]]=label
        np.save(out/f"predicted_labels_K{k}.npy",pred)
        evaluation=ref.evaluate_final_clustering(true,pred,names)
        metrics,per_bundle,matrix_rows,cluster_best,bundle_best,unmatched,fragmentation,mixing=evaluation
        atomic_json(out/f"metrics_K{k}.json",metrics)
        ref.write_csv(out/f"bundle_metrics_K{k}.csv",per_bundle)
        ref.write_csv(out/f"fragmentation_K{k}.csv",fragmentation)
        ref.write_csv(out/f"mixing_K{k}.csv",mixing)
        status[str(k)]="completed"
    atomic_json(out/"k_status.json",status)
    return {"k_status":status,"candidate_count":candidate_count}

def run_one(subject,args):
    out=RESULT_ROOT/"comparison"/"qb_carefine_agglo"/subject
    cfg={"method":"qb_carefine_agglo","implementation_name":"QB_HardIDK_Agglo",
         "input_order_validation":"QuickBundles receives a seed-1110 bijective permutation and maps members back",
         "subject":subject,"k_values":K_VALUES,**QB_HARDIDK}
    return run_guarded(worker,subject,out,cfg,args.resume,args.overwrite)

def main():
    p=add_batch_args(argparse.ArgumentParser()); p.set_defaults(workers=WORKERS["qb_hardidk_agglo"]); a=p.parse_args()
    subjects=[line.strip() for line in (ROOT/"common_test_subjects.txt").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(subjects)!=81 or len(set(subjects))!=81 or {"sub-1113","sub-1148"}.intersection(subjects):
        raise ValueError("common_test_subjects.txt must contain exactly the 81 unique common-test subjects")
    if a.subjects:
        selected=set(a.subjects); subjects=[subject for subject in subjects if subject in selected]
    if a.dry_run: print(json.dumps({"subjects":subjects,"workers":a.workers},indent=2)); return
    parallel_map(partial(run_one,args=a),subjects,a.workers)
if __name__=="__main__": main()
