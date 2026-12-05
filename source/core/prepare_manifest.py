import csv, json
from pathlib import Path
import numpy as np
from nibabel.streamlines import load
from config import DATA_ROOT, RESULT_ROOT

def main():
    RESULT_ROOT.mkdir(parents=True,exist_ok=True); rows=[]
    for trk in sorted(DATA_ROOT.glob("sub-*__full_brain.trk")):
        sid=trk.name.split("__")[0]; lab=DATA_ROOT/"labels"/f"{sid}__labels.npz"
        row={"subject_id":sid,"whole_brain_trk":str(trk),"ground_truth_dir":str(lab),
             "streamline_count":"","bundle_count":"","bundle_names":"","valid":False,"invalid_reason":""}
        try:
            count=int(load(str(trk),lazy_load=True).header["nb_streamlines"])
            z=np.load(lab,allow_pickle=False); names=z["class_names"].astype(str); counts=z["counts"].astype(int)
            if counts.sum()!=count: raise ValueError(f"label count {counts.sum()} != TRK count {count}")
            row.update(streamline_count=count,bundle_count=int((counts>0).sum()),
                       bundle_names=";".join(names[counts>0]),valid=True)
        except Exception as e: row["invalid_reason"]=str(e)
        rows.append(row)
    fields=list(rows[0]);
    with (RESULT_ROOT/"subjects_manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    valid=[r for r in rows if r["valid"]]
    maxb=max(int(r["bundle_count"]) for r in valid); candidates=[r for r in valid if int(r["bundle_count"])==maxb]
    median=float(np.median([int(r["streamline_count"]) for r in valid]))
    ref=sorted(candidates,key=lambda r:(abs(int(r["streamline_count"])-median),r["subject_id"]))[0]["subject_id"]
    (RESULT_ROOT/"recobundles_reference_subject.txt").write_text(ref+"\n",encoding="utf-8")
    excluded={"sub-1148",ref}; (RESULT_ROOT/"common_test_subjects.txt").write_text("\n".join(r["subject_id"] for r in valid if r["subject_id"] not in excluded)+"\n")
    print(json.dumps({"scanned":len(rows),"valid":len(valid),"reference":ref,"formal_n":len(valid)-len(excluded)},indent=2))
if __name__=="__main__": main()
