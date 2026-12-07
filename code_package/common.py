"""Shared settings and helpers used by all scripts (keeps the pipeline identical everywhere)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent
DATA, RESULTS, FIGS = ROOT / "data", ROOT / "results", ROOT / "figures"
for d in (RESULTS, FIGS):
    d.mkdir(exist_ok=True)

SEED = 42
N_INIT = 10
K = 3
MASTER = DATA / "pitcher_level_master_dataset_v1.csv"

META = ["session_pitch", "session", "session_mass_kg", "session_height_m",
        "age_yrs", "playing_level", "p_throws", "pitch_type"]
OUTCOMES = ["pitch_speed_mph", "elbow_varus_moment", "shoulder_internal_rotation_moment"]
# Dropped for high pairwise correlation (|r| > 0.85), 74 -> 68 variables
HIGH_CORR_DROP = ["rotation_hip_shoulder_separation_fp", "torso_anterior_tilt_br",
                  "torso_lateral_tilt_br", "torso_rotation_br",
                  "rear_grf_z_max", "lead_grf_z_max"]


def load_master(path=MASTER):
    return pd.read_csv(path)


def feature_sets(df):
    biomech = [c for c in df.columns if c not in META + OUTCOMES]          # 74
    cluster_vars = [c for c in biomech if c not in HIGH_CORR_DROP]         # 68
    assert len(biomech) == 74 and len(cluster_vars) == 68
    return biomech, cluster_vars


def zscore(df, cols):
    return StandardScaler().fit_transform(df[cols].values)


def fit_kmeans(X, k=K, seed=SEED, n_init=N_INIT):
    return KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit(X)


def load_clustered(path=MASTER):
    """Return df with a 'cluster' column, the 68 clustering vars and the z-scored matrix."""
    df = load_master(path)
    biomech, cluster_vars = feature_sets(df)
    X = zscore(df, cluster_vars)
    df["cluster"] = fit_kmeans(X).labels_
    return df, biomech, cluster_vars, X
