from __future__ import annotations
import csv,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from nibabel.streamlines import Tractogram,load,save
from config import DATA_ROOT,RESULT_ROOT
csv.field_size_limit(sys.maxsize)

def save_group(source,indices,path):
    indices=np.asarray(indices,dtype=int);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return
    tract=Tractogram([source.tractogram.streamlines[i] for i in indices],affine_to_rasmm=np.eye(4))
    save(tract,str(path),header=source.header)
def export_labels(source,labels,out,stage,rows):
    for label in sorted(x for x in np.unique(labels) if x>=0):
        idx=np.flatnonzero(labels==label);path=out/f"cluster_{int(label):03d}.trk";save_group(source,idx,path)
        rows.append({"cluster_id":int(label),"stage":stage,"streamline_count":len(idx),"hard_region_id":"","matched_bundle":"","Dice":"","Precision":"","Recall":""})
def choose(df,internal):
    q=df[(df.method=="QB-HardIDK-Agglo")&(df.K.astype(str)=="50")].set_index("subject_id")
    m=df[(df.method=="MiniBatchKMeans")&(df.K.astype(str)=="50")].set_index("subject_id")
    delta=(q.dice-m.dice).dropna().sort_values();med=delta.median();inside=internal.set_index("subject_id")
    return {"best":delta.index[-1],"failure":delta.index[0],"median":(delta-med).abs().idxmin(),
            "complex":inside["hard_region_streamline_ratio"].astype(float).idxmax()}
def main():
    df=pd.read_csv(RESULT_ROOT/"comparison"/"subject_metrics.csv");inside=pd.read_csv(RESULT_ROOT/"comparison"/"internal_metrics.csv")
    selected=choose(df,inside);root=RESULT_ROOT/"typical_trk";root.mkdir(parents=True,exist_ok=True)
    (root/"selected_subjects.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
    for role,sid in selected.items():
        src=load(str(DATA_ROOT/f"{sid}__full_brain.trk"));base=root/sid;rows=[]
        q=np.load(RESULT_ROOT/"comparison"/"QuickBundles"/"thr10"/"subjects"/sid/"predictions.npz");export_labels(src,q[q.files[0]],base/"quickbundles"/"final_clusters","quickbundles_final",rows)
        for k in (20,50,100):
            z=np.load(RESULT_ROOT/"comparison"/"MiniBatchKMeans"/f"k{k}"/"subjects"/sid/"predictions.npz");export_labels(src,z[z.files[0]],base/"minibatch_kmeans"/f"K{k}",f"minibatch_K{k}",rows)
        rp=RESULT_ROOT/"comparison"/"recobundles_fixed_reference"/sid/"predicted_labels.npy"
        if rp.exists():
            lab=np.load(rp);export_labels(src,lab,base/"recobundles"/"recognized_bundles","recobundles",rows);save_group(src,np.flatnonzero(lab<0),base/"recobundles"/"unrecognized.trk")
        qb=RESULT_ROOT/"comparison"/"qb_hardidk_agglo"/sid
        for k in (20,50,100):
            label_path=qb/f"predicted_labels_K{k}.npy"
            if label_path.exists():export_labels(src,np.load(label_path),base/"qb_hardidk_agglo"/f"final_K{k}",f"qb_final_K{k}",rows)
        valid=np.load(qb/"core"/"valid_original_indices.npy")
        with np.load(qb/"core"/"microcluster_members.npz") as z:
            micro={i:z[key].copy() for i,key in enumerate(z.files)}
            for i,members in micro.items():
                save_group(src,valid[members],base/"qb_hardidk_agglo"/"qb_microclusters"/f"cluster_{i:03d}.trk");rows.append({"cluster_id":i,"stage":"qb_microclusters","streamline_count":len(members),"hard_region_id":"","matched_bundle":"","Dice":"","Precision":"","Recall":""})
        micro_rows=list(csv.DictReader((qb/"core"/"microcluster_statistics.csv").open(encoding="utf-8-sig")))
        for x in micro_rows:
            if str(x["is_hard_core"]).lower()=="true":
                i=int(x["microcluster_id"]);save_group(src,valid[micro[i]],base/"qb_hardidk_agglo"/"hard_core_microclusters"/f"cluster_{i:03d}.trk");rows.append({"cluster_id":i,"stage":"hard_core_microclusters","streamline_count":len(micro[i]),"hard_region_id":x["region_id"],"matched_bundle":"","Dice":"","Precision":"","Recall":""})
        for x in csv.DictReader((qb/"core"/"hard_region_statistics.csv").open(encoding="utf-8-sig")):
            ids=[int(v) for v in x["all_microcluster_ids"].split(";") if v];members=np.concatenate([micro[i] for i in ids]);rid=int(x["region_id"]);save_group(src,valid[members],base/"qb_hardidk_agglo"/"hard_regions"/f"cluster_{rid:03d}.trk");rows.append({"cluster_id":rid,"stage":"hard_regions","streamline_count":len(members),"hard_region_id":rid,"matched_bundle":"","Dice":"","Precision":"","Recall":""})
        for n,x in enumerate(csv.DictReader((qb/"core"/"representative_streamlines.csv").open(encoding="utf-8-sig"))):
            i=int(x["original_streamline_index"]);save_group(src,[valid[i]],base/"qb_hardidk_agglo"/"representative_streamlines"/f"cluster_{n:03d}.trk");rows.append({"cluster_id":n,"stage":"representative_streamlines","streamline_count":1,"hard_region_id":x["region_id"],"matched_bundle":"","Dice":"","Precision":"","Recall":""})
        with np.load(qb/"core"/"candidate_members.npz") as z:
            candidates={i:z[key].copy() for i,key in enumerate(z.files)}
            for i,members in candidates.items():save_group(src,valid[members],base/"qb_hardidk_agglo"/"candidate_clusters"/f"cluster_{i:03d}.trk");rows.append({"cluster_id":i,"stage":"candidate_clusters","streamline_count":len(members),"hard_region_id":"","matched_bundle":"","Dice":"","Precision":"","Recall":""})
        for x in csv.DictReader((qb/"core"/"local_subcluster_statistics.csv").open(encoding="utf-8-sig")):
            i=int(x["candidate_id"]);save_group(src,valid[candidates[i]],base/"qb_hardidk_agglo"/"local_refined_clusters"/f"cluster_{i:03d}.trk");rows.append({"cluster_id":i,"stage":"local_refined_clusters","streamline_count":len(candidates[i]),"hard_region_id":x["region_id"],"matched_bundle":"","Dice":"","Precision":"","Recall":""})
        pd.DataFrame(rows).to_csv(base/"cluster_manifest.csv",index=False)
if __name__=="__main__":main()
