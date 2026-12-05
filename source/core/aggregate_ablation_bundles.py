from pathlib import Path

import pandas as pd


root = Path(
    "/data/hxl/QB_HardIDK_83_runs/paper_completion_5exp_w5_20260723/"
    "results/01_k40_component_ablation/subjects"
)
output = Path(
    "/data/hxl/QB_HardIDK_83_runs/paper_completion_5exp_w5_20260723/"
    "results/01_k40_component_ablation/bundle_metrics_full_vs_noidk_K40.csv"
)
frames = []
for configuration in ("Full", "NoIDK"):
    for path in sorted((root / configuration).glob("sub-*/bundle_metrics_K40.csv")):
        frame = pd.read_csv(path)
        frame.insert(0, "configuration", configuration)
        frame.insert(1, "subject_id", path.parent.name)
        frames.append(frame)
data = pd.concat(frames, ignore_index=True)
data.to_csv(output, index=False)
print(output)
print(data.groupby("configuration").size())
