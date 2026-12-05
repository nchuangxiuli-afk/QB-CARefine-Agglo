from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon
from config import RESULT_ROOT, K_VALUES, RANDOM_SEED

METRICS=["dice","ari","nmi","purity","precision","recall","jaccard"]
def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty(len(p)); running=0
    for rank,i in enumerate(order): running=max(running,(len(p)-rank)*p[i]);out[i]=min(1,running)
    return out
def bootstrap_delta(a,b,rng,n=5000):
    d=np.asarray(a)-np.asarray(b); means=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(n)])
    return d.mean(),*np.quantile(means,[.025,.975])
def main():
    src=RESULT_ROOT/"comparison"/"subject_metrics.csv"; df=pd.read_csv(src); df=df[df["set"]=="common_test"]
    out=RESULT_ROOT/"analysis";out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(RANDOM_SEED);rows=[]
    for k in K_VALUES:
        for metric in METRICS:
            a=df[(df.method=="QB-HardIDK-Agglo")&(df.K.astype(str)==str(k))].set_index("subject_id")[metric]
            b=df[(df.method=="MiniBatchKMeans")&(df.K.astype(str)==str(k))].set_index("subject_id")[metric]
            ids=a.index.intersection(b.index); x=a.loc[ids].to_numpy();y=b.loc[ids].to_numpy()
            if not len(ids):continue
            stat,p=wilcoxon(x,y,zero_method="zsplit");delta=x-y
            rb=(np.sum(delta>0)-np.sum(delta<0))/len(delta);mean,lo,hi=bootstrap_delta(x,y,rng)
            rows.append({"K":k,"metric":metric,"n":len(ids),"wilcoxon_stat":stat,"p":p,"rank_biserial":rb,
                         "mean_delta":mean,"bootstrap_ci_low":lo,"bootstrap_ci_high":hi})
    res=pd.DataFrame(rows);res["p_holm"]=holm(res.p) if len(res) else [];res.to_csv(out/"paired_statistics.csv",index=False)
    intern=pd.read_csv(RESULT_ROOT/"comparison"/"internal_metrics.csv")
    merged=df[df.method=="QB-HardIDK-Agglo"].merge(intern,on="subject_id",suffixes=("","_internal"));corr=[]
    drivers=["total_streamlines","quickbundles_microcluster_count","hard_region_count","hard_region_streamline_ratio","boundary_streamline_ratio","candidate_cluster_count_before_merge","true_bundle_count"]
    for k in K_VALUES:
        q=df[(df.method=="QB-HardIDK-Agglo")&(df.K.astype(str)==str(k))].set_index("subject_id")
        m=df[(df.method=="MiniBatchKMeans")&(df.K.astype(str)==str(k))].set_index("subject_id")
        for metric in ["dice","ari","nmi"]:
            delta=(q[metric]-m[metric]).rename("delta")
            for driver in drivers:
                if driver not in intern:continue
                z=delta.to_frame().join(intern.set_index("subject_id")[[driver]]).dropna();rho,p=spearmanr(z.delta,z[driver])
                corr.append({"K":k,"metric":metric,"driver":driver,"n":len(z),"spearman_rho":rho,"p":p})
    pd.DataFrame(corr).to_csv(out/"advantage_correlations.csv",index=False)
    q50=df[(df.method=="QB-HardIDK-Agglo")&(df.K.astype(str)=="50")].set_index("subject_id")
    m50=df[(df.method=="MiniBatchKMeans")&(df.K.astype(str)=="50")].set_index("subject_id");ids=q50.index.intersection(m50.index);delta=(q50.loc[ids,"dice"]-m50.loc[ids,"dice"]).sort_values()
    bundle=pd.read_csv(RESULT_ROOT/"comparison"/"bundle_metrics.csv");bq=bundle[(bundle.method=="QB-HardIDK-Agglo")&(bundle.K.astype(str)=="50")].groupby("bundle_name").dice.mean();bm=bundle[(bundle.method=="MiniBatchKMeans")&(bundle.K.astype(str)=="50")].groupby("bundle_name").dice.mean();benefit=(bq-bm).dropna().sort_values(ascending=False)
    qks=df[df.method=="QB-HardIDK-Agglo"].copy();mks=df[df.method=="MiniBatchKMeans"].copy();qks=qks[qks.K.astype(str).isin([str(k) for k in K_VALUES])];mks=mks[mks.K.astype(str).isin([str(k) for k in K_VALUES])]
    qstab=qks.groupby("subject_id").dice.std().mean();mstab=mks.groupby("subject_id").dice.std().mean()
    runtime_delta=float(q50.loc[ids,"runtime_seconds"].mean()-m50.loc[ids,"runtime_seconds"].mean()) if q50.loc[ids,"runtime_seconds"].notna().any() else np.nan
    memory_delta=float(q50.loc[ids,"peak_memory_mb"].mean()-m50.loc[ids,"peak_memory_mb"].mean()) if q50.loc[ids,"peak_memory_mb"].notna().any() else np.nan
    reco=df[df.method=="RecoBundles"];reco_text=(f"Current mean unrecognized ratio is {reco.unrecognized_ratio.mean():.3%} over {reco.subject_id.nunique()} completed subjects; this will be refreshed after the full batch." if len(reco) else "RecoBundles batch results are pending.")
    report="# QB-HardIDK-Agglo result analysis\n\nFormal paired statistics use only `common_test`. Correlations indicate association, not causation.\n\n## Direct answers to the eight analysis questions\n\n"
    report+=f"1. **Complex subjects.** See `advantage_correlations.csv`; positive associations with hard-streamline ratio, boundary ratio or microcluster count are treated only as possible explanations, not causal effects.\n2. **Bundles benefiting most.** At K=50 the five largest mean Dice gains are: {', '.join(f'{x} ({benefit[x]:+.3f})' for x in benefit.head(5).index)}.\n3. **Cross-bundle merging.** The paired purity and precision changes in `paired_statistics.csv` are the prespecified proxies; improvements suggest fewer erroneous merges but do not prove a mechanism.\n4. **Within-bundle fragmentation.** Bundle Dice/recall and top-cluster statistics are used as proxies; improvements suggest reduced over-fragmentation.\n5. **Stability across K.** Mean subject-level Dice SD across requested K values is {qstab:.4f} for QB-HardIDK-Agglo versus {mstab:.4f} for MiniBatchKMeans (lower is more stable).\n6. **RecoBundles unrecognized streamlines.** {reco_text}\n7. **Runtime and memory cost.** At K=50 the current mean QB minus MiniBatch cost is {runtime_delta:+.1f} s and {memory_delta:+.1f} MB.\n8. **Remaining failures.** The five lowest K=50 Dice gains are: {', '.join(f'{x} ({delta[x]:+.3f})' for x in delta.head(5).index)}.\n\n## Paired tests\n\n"+res.to_markdown(index=False)
    (out/"analysis_report.md").write_text(report,encoding="utf-8")
if __name__=="__main__":main()
