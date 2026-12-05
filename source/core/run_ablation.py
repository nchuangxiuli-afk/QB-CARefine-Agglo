from __future__ import annotations
import argparse,json
from functools import partial
from pathlib import Path
import numpy as np,pandas as pd
from config import RESULT_ROOT,QB_HARDIDK
from common import parallel_map,run_guarded
from run_qb_hardidk_agglo import worker

COMPONENTS={"Full":{},"NoIDK":{"variant":"NoIDK"},"MDFBoundaryOnly":{"boundary_mdf_weight":1.0,"boundary_idk_weight":0.0},
            "MDFGlobalOnly":{"global_mdf_weight":1.0,"global_endpoint_weight":0.0,"global_direction_weight":0.0,"global_length_weight":0.0},
            "NoHardRouting":{"hard_ratio":1.0}}
FACTORS={"hard_ratio":[.10,.20,.30],"neighbor_count":[1,3,5],"local_cluster_ratio":[.40,.60,.80],
         "boundary_confidence_threshold":[.10,.15,.20],"qb_threshold":[8.,10.,12.]}
DISTANCES={"MDF_only":[1,0,0,0],"MDF_endpoint":[.67,.33,0,0],"without_length":[.56,.28,.16,0],"full":[.50,.25,.15,.10]}
def select_subjects():
    inside=pd.read_csv(RESULT_ROOT/"comparison"/"internal_metrics.csv")
    allowed=set((RESULT_ROOT/"common_test_subjects.txt").read_text().split())
    inside=inside[inside.subject_id.isin(allowed)].drop_duplicates("subject_id");a=pd.qcut(inside.total_streamlines.astype(float),3,labels=False,duplicates="drop");b=pd.qcut(inside.quickbundles_microcluster_count.astype(float),2,labels=False,duplicates="drop");inside=inside.assign(stratum=a.astype(str)+"_"+b.astype(str))
    chosen=[]
    for _,g in inside.groupby("stratum"):chosen.extend(g.sort_values("subject_id").subject_id.iloc[:2].tolist())
    if len(chosen)<12:chosen.extend(x for x in inside.sort_values("subject_id").subject_id if x not in chosen)
    return chosen[:12]
def jobs(subjects):
    result=[]
    for name,change in COMPONENTS.items():result += [("component",name,s,change) for s in subjects]
    for factor,values in FACTORS.items():
        for value in values:result += [("parameter",f"{factor}={value}",s,{factor:value}) for s in subjects]
    keys=["global_mdf_weight","global_endpoint_weight","global_direction_weight","global_length_weight"]
    for name,weights in DISTANCES.items():result += [("parameter",f"global_distance={name}",s,dict(zip(keys,weights))) for s in subjects]
    return result
def execute(job,args):
    kind,name,sid,change=job;change=dict(change);cfg=dict(QB_HARDIDK);variant=change.pop("variant",None);cfg.update(change)
    out=RESULT_ROOT/"ablation"/kind/name.replace("=","_")/sid
    meta={"method":"qb_hardidk_ablation","subject":sid,"experiment":name,"variant":variant,"algorithm_config":cfg}
    return run_guarded(worker,sid,out,meta,args.resume,args.overwrite)
def aggregate():
    rows=[]
    for kind in ("component","parameter"):
        for f in (RESULT_ROOT/"ablation"/kind).glob("*/*/metrics_K*.json"):
            k=int(f.stem.split("K")[-1])
            if k not in (20,50,100):continue
            metric=json.loads(f.read_text());rows.append({"kind":kind,"configuration":f.parents[1].name,"subject_id":f.parent.name,"K":k,**metric})
    d=pd.DataFrame(rows);d[d.kind=="component"].to_csv(RESULT_ROOT/"ablation"/"component_ablation.csv",index=False);d[d.kind=="parameter"].to_csv(RESULT_ROOT/"ablation"/"parameter_sensitivity.csv",index=False)
    (RESULT_ROOT/"ablation"/"ablation_report.md").write_text("# Ablation report\n\n"+(d.groupby(["kind","configuration","K"])[["dice","ari","nmi","precision","recall"]].mean().to_markdown() if len(d) else "No completed jobs."),encoding="utf-8")
def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=3);p.add_argument("--resume",action="store_true");p.add_argument("--overwrite",action="store_true");p.add_argument("--dry-run",action="store_true");a=p.parse_args();subjects=select_subjects();all_jobs=jobs(subjects)
    (RESULT_ROOT/"ablation").mkdir(parents=True,exist_ok=True);(RESULT_ROOT/"ablation"/"selected_subjects.json").write_text(json.dumps(subjects,indent=2))
    if a.dry_run:print(json.dumps({"subjects":subjects,"jobs":len(all_jobs)},indent=2));return
    parallel_map(partial(execute,args=a),all_jobs,a.workers);aggregate()
if __name__=="__main__":main()
