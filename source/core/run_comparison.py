from __future__ import annotations
import csv, importlib.util, json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
from config import DATA_ROOT, RESULT_ROOT, K_VALUES
from common import load_labels

ROOT=Path(__file__).resolve().parent
def refmod():
    s=importlib.util.spec_from_file_location("comparison_reference",ROOT/"reference"/"run_subject_1148_qb_hardidk_agglo.py")
    m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m
def prediction(path):
    z=np.load(path); return z[z.files[0]]
@lru_cache(maxsize=8)
def subject_truth(sid):return load_labels(DATA_ROOT/"labels"/f"{sid}__labels.npz")
def existing_rows(sid,method,k,folder):
    metric=next(csv.DictReader((folder/"metrics.csv").open(encoding="utf-8-sig")))
    base={"subject_id":sid,"method":method,"K":k,"set":"","unrecognized_ratio":0.0,
          **{x:metric.get(x,"") for x in ("dice","f1","ari","nmi","purity","precision","recall")},
          "jaccard":"","predicted_cluster_count":metric.get("cluster_number",""),"true_bundle_count":"",
          "runtime_seconds":metric.get("runtime_seconds",""),"peak_memory_mb":metric.get("memory_mb","")}
    parts=[]
    per=folder/"per_class.csv"
    if per.exists():
        for x in csv.DictReader(per.open(encoding="utf-8-sig")):
            parts.append({"subject_id":sid,"method":method,"K":k,"bundle_id":x.get("class_id"),"bundle_name":x.get("class_name"),
                          "bundle_size":x.get("support"),"precision":x.get("precision"),"recall":x.get("recall"),"dice":x.get("dice"),"f1":x.get("f1")})
    if parts:
        dice_values=np.asarray([float(x["dice"]) for x in parts]);base["jaccard"]=float(np.mean(dice_values/(2.0-dice_values)))
        base["true_bundle_count"]=len(parts)
    return base,parts
def fast_evaluate(true_labels,predicted,class_names,precomputed=None):
    n_true=len(class_names);n_pred=int(predicted.max())+1
    contingency=np.bincount(true_labels*n_pred+predicted,minlength=n_true*n_pred).reshape(n_true,n_pred)
    rows,cols=linear_sum_assignment(-contingency);true_to_pred={int(r):int(c) for r,c in zip(rows,cols)}
    bundle_sizes=contingency.sum(1);cluster_sizes=contingency.sum(0);parts=[];pv=[];rv=[];dv=[];jv=[]
    for i,name in enumerate(class_names):
        c=true_to_pred.get(i,-1);inter=int(contingency[i,c]) if c>=0 else 0;cs=int(cluster_sizes[c]) if c>=0 else 0;bs=int(bundle_sizes[i])
        precision=inter/cs if cs else 0.;recall=inter/bs if bs else 0.;dice=2*inter/(cs+bs) if cs+bs else 0.;union=cs+bs-inter;jaccard=inter/union if union else 0.
        pv.append(precision);rv.append(recall);dv.append(dice);jv.append(jaccard);parts.append({"bundle_id":i,"bundle_name":str(name),"matched_cluster":c,"intersection":inter,"cluster_size":cs,"bundle_size":bs,"cluster_purity_precision":precision,"original_bundle_recall":recall,"dice":dice,"jaccard":jaccard})
    metrics=dict(precomputed) if precomputed is not None else {"dice":float(np.mean(dv)),"f1":float(np.mean(dv)),"ari":float(adjusted_rand_score(true_labels,predicted)),"nmi":float(normalized_mutual_info_score(true_labels,predicted)),"purity":float(contingency.max(0).sum()/len(true_labels)),"precision":float(np.mean(pv)),"recall":float(np.mean(rv)),"jaccard":float(np.mean(jv)),"predicted_cluster_count":n_pred,"true_bundle_count":n_true}
    return metrics,parts
def one_row(ref,sid,method,k,pred,runtime=np.nan,peak=np.nan,precomputed=None):
    truth,names=subject_truth(sid)
    pred=np.asarray(pred,dtype=np.int32);unrecognized=float((pred<0).mean())
    evaluated=pred.copy()
    if np.any(evaluated<0): evaluated[evaluated<0]=int(evaluated.max(initial=-1))+1
    _,evaluated=np.unique(evaluated,return_inverse=True)
    metrics,per_bundle=fast_evaluate(truth,evaluated,names,precomputed)
    base={"subject_id":sid,"method":method,"K":k,"runtime_seconds":runtime,"peak_memory_mb":peak,"unrecognized_ratio":unrecognized,**metrics}
    bundles=[{"subject_id":sid,"method":method,"K":k,**x} for x in per_bundle]
    return base,bundles
def main():
    ref=refmod(); common=set((RESULT_ROOT/"common_test_subjects.txt").read_text().split())
    subjects=[x.strip() for x in (RESULT_ROOT/"subjects_manifest.csv").read_text(encoding="utf-8-sig").splitlines()[1:] if x.strip()]
    subjects=[x.split(",",1)[0] for x in subjects]; rows=[];bundles=[];internal=[]
    for sid in subjects:
        sources=[]
        q=RESULT_ROOT/"comparison"/"QuickBundles"/"thr10"/"subjects"/sid
        if (q/"metrics.csv").exists():
            base,part=existing_rows(sid,"QuickBundles","natural",q);base["set"]="common_test" if sid in common else "all83_only";rows.append(base);bundles.extend(part)
        for k in K_VALUES:
            m=RESULT_ROOT/"comparison"/"MiniBatchKMeans"/f"k{k}"/"subjects"/sid
            if (m/"metrics.csv").exists():
                base,part=existing_rows(sid,"MiniBatchKMeans",k,m);base["set"]="common_test" if sid in common else "all83_only";rows.append(base);bundles.extend(part)
            h=RESULT_ROOT/"comparison"/"qb_hardidk_agglo"/sid/f"predicted_labels_K{k}.npy"
            if h.exists(): sources.append(("QB-HardIDK-Agglo",k,np.load(h),json.loads((h.parent/f"metrics_K{k}.json").read_text())))
        r=RESULT_ROOT/"comparison"/"recobundles_fixed_reference"/sid/"predicted_labels.npy"
        if r.exists(): sources.append(("RecoBundles","reference",np.load(r),None))
        for method,k,pred,precomputed in sources:
            runtime=peak=np.nan
            if method=="QB-HardIDK-Agglo":
                summary=RESULT_ROOT/"comparison"/"qb_hardidk_agglo"/sid/"core"/"subject_1148_summary.csv"
                if summary.exists():
                    x=next(csv.DictReader(summary.open(encoding="utf-8-sig")));runtime=float(x["runtime_seconds"]);peak=float(x["peak_memory_mb"])
            elif method=="RecoBundles":
                done=RESULT_ROOT/"comparison"/"recobundles_fixed_reference"/sid/"completed.json"
                if done.exists():runtime=float(json.loads(done.read_text())["runtime_seconds"])
            base,part=one_row(ref,sid,method,k,pred,runtime,peak,precomputed);base["set"]="common_test" if sid in common else "all83_only"
            rows.append(base);bundles.extend(part)
        summary=RESULT_ROOT/"comparison"/"qb_hardidk_agglo"/sid/"core"/"subject_1148_summary.csv"
        if summary.exists():
            x=next(csv.DictReader(summary.open(encoding="utf-8-sig")));internal.append({"subject_id":sid,**x})
    out=RESULT_ROOT/"comparison";ref.write_csv(out/"subject_metrics.csv",rows);ref.write_csv(out/"bundle_metrics.csv",bundles)
    ref.write_csv(out/"runtime_metrics.csv",rows);ref.write_csv(out/"internal_metrics.csv",internal)
    print(json.dumps({"subject_metric_rows":len(rows),"bundle_metric_rows":len(bundles),"subjects":len(set(x["subject_id"] for x in rows))},indent=2))
if __name__=="__main__":main()
