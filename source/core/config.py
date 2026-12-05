import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("QBCARE_DATA_ROOT", "/data/hxl/full_brain_83"))
RUN_ROOT = Path(os.environ.get("QBCARE_RUN_ROOT", str(PROJECT_ROOT.parent.parent)))
RESULT_ROOT = Path(os.environ.get("QBCARE_RESULT_ROOT", str(RUN_ROOT / "outputs")))
CACHE_ROOT = Path(os.environ.get("QBCARE_CACHE_ROOT", str(RUN_ROOT / "cache")))
K_VALUES = [40]
RANDOM_SEED = 1110

WORKERS = {
    "quickbundles": 6,
    "minibatch_kmeans": 12,
    "recobundles": 12,
    "qb_hardidk_agglo": 5,
    "evaluation": 8,
}

QB_HARDIDK = {
    "k_final": 40,
    "resample_points": 32,
    "qb_threshold": 8.0,
    "qb_mdf_points": 12,
    "hard_ratio": 0.2,
    "neighbor_count": 3,
    "local_cluster_ratio": 0.6,
    "representative_scale": 2.0,
    "representative_min": 5,
    "representative_max": 50,
    "representative_candidate_max": 2000,
    "idk_psi": 50,
    "idk_iterations": 50,
    "boundary_confidence_threshold": 0.2,
    "boundary_mdf_weight": 0.5,
    "boundary_idk_weight": 0.5,
    "difficulty_complexity_weight": 0.5,
    "difficulty_ambiguity_weight": 0.5,
    "global_mdf_weight": 0.5,
    "global_endpoint_weight": 0.25,
    "global_direction_weight": 0.15,
    "global_length_weight": 0.1,
    "distance_batch_size": 512,
    "idk_transform_batch_size": 2048,
    "radius_sample_max": 2000,
    "medoid_candidate_max": 250,
    "final_medoid_candidate_max": 100,
    "final_medoid_evaluation_max": 2000,
    "random_state": RANDOM_SEED,
}

# Retained only because other project modules import this symbol. This run executes
# QB-HardIDK-Agglo only and never invokes RecoBundles.
RECOBUNDLES = {
    "model_clust_thr": 2.5,
    "reduction_thr": 15.0,
    "reduction_distance": "mdf",
    "pruning_thr": 8.0,
    "pruning_distance": "mdf",
    "slr": False,
    "global_slr": True,
    "slr_select_random": 2000,
    "random_seed": RANDOM_SEED,
    "cluster_threshold": 25.0,
    "nb_points": 20,
    "greater_than": 0.0,
    "less_than": 1000000.0,
    "num_threads": 4,
}
