from pathlib import Path
import pandas as pd
from config import RESULT_ROOT
def main():
    comp=RESULT_ROOT/"comparison"/"subject_metrics.csv";stats=RESULT_ROOT/"analysis"/"paired_statistics.csv";corr=RESULT_ROOT/"analysis"/"advantage_correlations.csv"
    lines=["# QB-HardIDK-Agglo 83-subject experiment","","## Cohorts","","- `all83`: descriptive results for every valid subject.","- `common_test`: paired formal statistics excluding sub-1148 and the RecoBundles reference subject.",""]
    if comp.exists():
        d=pd.read_csv(comp);lines += ["## Descriptive results","",d.groupby(["method","K"],dropna=False)[["dice","ari","nmi","runtime_seconds","peak_memory_mb"]].agg(["count","mean","std","median"]).to_markdown(),""]
    if stats.exists():lines += ["## Paired inference","",pd.read_csv(stats).to_markdown(index=False),""]
    if corr.exists():lines += ["## Advantage associations","","Spearman associations are possible explanations only and are not interpreted causally.","",pd.read_csv(corr).to_markdown(index=False),""]
    ab=RESULT_ROOT/"ablation"/"ablation_report.md"
    if ab.exists():lines += ["## Ablation and sensitivity","",ab.read_text(encoding="utf-8"),""]
    lines += ["## Reproducibility","","Random seed: 1110. BLAS/OpenMP thread counts were fixed at one per process. Every subject task stores configuration, runtime, completion, and failure markers."]
    (RESULT_ROOT/"final_report.md").write_text("\n".join(lines),encoding="utf-8")
if __name__=="__main__":main()
