# Reference audit

## Directly reused functions

All algorithmic classes and functions from the pinned reference are imported unchanged, including preprocessing, QuickBundles microclustering, complexity/ambiguity scoring, hard-region routing, representative selection and weighting, fitted IDK mapping, local weighted MiniBatchKMeans, boundary assignment, candidate construction, global distance calculation, weighted agglomeration, label mapping, and evaluation.

## Parameterized values

`subject`, `whole_brain_path`, `ground_truth_path`, `output_dir`, and the requested K values are supplied by the batch wrapper. All validated numerical defaults remain identical to the reference configuration.

## Added interfaces

- Cache: each subject preserves candidate memberships, candidate distances/scalers, and the full merge history; configuration hashes control resume validity.
- Multi-K: the unchanged agglomerator runs once to K=10. Partitions at K=20/30/40/50/100 are reconstructed from the same merge history, so IDK is never rerun for another K.
- Batch: every runner exposes `--subjects --workers --resume --overwrite --dry-run`.
- Output: per-task `completed.json`, `failed.json`, `config_used.json`, and `runtime.json`.
