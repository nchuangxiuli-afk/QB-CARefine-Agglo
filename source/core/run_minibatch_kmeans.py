import argparse,json,subprocess
from functools import partial
from config import RESULT_ROOT,WORKERS
from common import add_batch_args,parallel_map,read_subjects
SCRIPT="/home/hxl/trackfiber/run_minibatch_kmeans.py"
CONFIG="/home/hxl/trackfiber/experiments/QB_HardIDK_83/baseline_config.yaml"
def one(subject,args):
    cmd=["/opt/anaconda3/bin/python",SCRIPT,"--config",CONFIG,"--subject",subject]
    if args.overwrite:cmd.append("--force")
    subprocess.run(cmd,check=True);return subject
def main():
    p=add_batch_args(argparse.ArgumentParser());p.set_defaults(workers=WORKERS["minibatch_kmeans"]);a=p.parse_args();s=read_subjects(RESULT_ROOT/"subjects_manifest.csv",a.subjects)
    if a.dry_run:print(json.dumps({"subjects":s,"workers":a.workers},indent=2));return
    parallel_map(partial(one,args=a),s,a.workers)
if __name__=="__main__":main()
