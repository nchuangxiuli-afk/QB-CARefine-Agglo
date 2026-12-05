from __future__ import annotations
import csv,hashlib,json,sys
from pathlib import Path
from config import RESULT_ROOT,K_VALUES,RECOBUNDLES
from common import task_complete
ROOT=Path(__file__).resolve().parent;errors=[]
def require(ok,msg):
    if not ok:errors.append(msg)
def count(root,name="completed.json"):return len(list(Path(root).glob(f"**/{name}")))
def main():
    manifest=RESULT_ROOT/"subjects_manifest.csv";rows=list(csv.DictReader(manifest.open(encoding="utf-8-sig"))) if manifest.exists() else []
    require(len(rows)==83,"subjects_manifest must contain 83 rows");require(sum(str(x.get("valid","")).lower() in ("true","1") for x in rows)==83,"all 83 subjects must be valid")
    common=(RESULT_ROOT/"common_test_subjects.txt").read_text().split() if (RESULT_ROOT/"common_test_subjects.txt").exists() else [];require(len(common)==81,"common_test must contain 81 subjects")
    ref=ROOT/"reference"/"run_subject_1148_qb_hardidk_agglo.py";digest=hashlib.sha256(ref.read_bytes()).hexdigest() if ref.exists() else "";require(digest=="7cc5b6de0311bad9aaa53bef5c90067a2a855de3e606e0300ddf5eac32ae4e70","reference SHA-256 mismatch")
    require(len(list((RESULT_ROOT/"comparison"/"QuickBundles"/"thr10"/"subjects").glob("*/completed.json")))==83,"QuickBundles completion count != 83")
    for k in K_VALUES:require(len(list((RESULT_ROOT/"comparison"/"MiniBatchKMeans"/f"k{k}"/"subjects").glob("*/completed.json")))==83,f"MiniBatchKMeans K{k} completion count != 83")
    require(len(list((RESULT_ROOT/"comparison"/"qb_hardidk_agglo").glob("*/completed.json")))==83,"QB-HardIDK completion count != 83")
    reco_root=RESULT_ROOT/"comparison"/"recobundles_fixed_reference"
    reco_ref=(RESULT_ROOT/"recobundles_reference_subject.txt").read_text().strip() if (RESULT_ROOT/"recobundles_reference_subject.txt").exists() else ""
    reco_subjects=[r["subject_id"] for r in rows if str(r.get("valid","")).lower() in ("true","1") and r["subject_id"]!=reco_ref]
    reco_valid=[]
    for subject in reco_subjects:
        cfg={"method":"recobundles","subject":subject,"reference_subject":reco_ref,**RECOBUNDLES}
        out=reco_root/subject
        if task_complete(out,cfg) and (out/"predicted_labels.npy").exists() and (out/"recognition_summary.json").exists():
            reco_valid.append(subject)
    require(len(reco_valid)==82,f"RecoBundles current-config completion count != 82 (got {len(reco_valid)}; reference excluded)")
    require(not list(reco_root.glob("*/failed.json")),"RecoBundles has failed markers")
    for name in ("subject_metrics.csv","bundle_metrics.csv","runtime_metrics.csv","internal_metrics.csv"):
        p=RESULT_ROOT/"comparison"/name;require(p.exists() and p.stat().st_size>100,name+" missing/empty")
    for name in ("paired_statistics.csv","advantage_correlations.csv","analysis_report.md"):
        p=RESULT_ROOT/"analysis"/name;require(p.exists() and p.stat().st_size>100,name+" missing/empty")
    for name in ("component_ablation.csv","parameter_sensitivity.csv","ablation_report.md"):
        p=RESULT_ROOT/"ablation"/name;require(p.exists() and p.stat().st_size>100,name+" missing/empty")
    selected_path=RESULT_ROOT/"typical_trk"/"selected_subjects.json";selected=json.loads(selected_path.read_text()) if selected_path.exists() else {};require(set(selected)=={"best","median","complex","failure"},"four typical roles missing")
    required=("qb_microclusters","hard_core_microclusters","hard_regions","representative_streamlines","local_refined_clusters","candidate_clusters","final_K20","final_K50")
    for sid in selected.values():
        base=RESULT_ROOT/"typical_trk"/sid;require((base/"cluster_manifest.csv").exists(),f"{sid} cluster_manifest missing")
        for stage in required:require((base/"qb_hardidk_agglo"/stage).is_dir(),f"{sid}/{stage} missing")
    report=RESULT_ROOT/"final_report.md";require(report.exists() and report.stat().st_size>1000,"final_report.md missing/short")
    result={"status":"passed" if not errors else "failed","errors":errors};(RESULT_ROOT/"validation_report.json").write_text(json.dumps(result,indent=2),encoding="utf-8");print(json.dumps(result,indent=2));return 1 if errors else 0
if __name__=="__main__":sys.exit(main())
