from pathlib import Path
import json,numpy as np
from dipy.tracking.streamline import transform_streamlines
from common import iter_trk
from config import DATA_ROOT,RESULT_ROOT
def sample(path,n=5000):
    items=[]
    for i,s in enumerate(iter_trk(path)):
        if i>=n:break
        items.append(np.asarray(s,dtype=np.float32))
    pts=np.concatenate(items);return items,{"min":pts.min(0).tolist(),"max":pts.max(0).tolist(),"mean":pts.mean(0).tolist(),"std":pts.std(0).tolist()}
def main():
    ref=(RESULT_ROOT/"recobundles_reference_subject.txt").read_text().strip();sid="sub-1001"
    _,a=sample(DATA_ROOT/f"{ref}__full_brain.trk");target,b=sample(DATA_ROOT/f"{sid}__full_brain.trk")
    affine=np.load(RESULT_ROOT/"comparison"/"recobundles_fixed_reference"/sid/"global_slr_affine.npy")
    moved=list(transform_streamlines(target,affine));pts=np.concatenate(moved);c={"min":pts.min(0).tolist(),"max":pts.max(0).tolist(),"mean":pts.mean(0).tolist(),"std":pts.std(0).tolist()}
    print(json.dumps({"reference":a,"target":b,"target_after_slr":c,"affine":affine.tolist()},indent=2))
if __name__=="__main__":main()
