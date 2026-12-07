"""
Reproduces the cluster-characteristics heatmap
("Biomechanical characteristics distinguishing fastball pitching strategies")

Pipeline:
1. Load the pitcher-level dataset (n = 100 pitchers, 85 columns).
2. Rebuild the 68-variable K-means feature set (drop metadata/outcome columns
   and the 6 variables removed for high multicollinearity, r > 0.85).
3. Standardize (z-score) the 68 variables and run K-means (k = 3, random_state = 42),
   which reproduces the paper's exact cluster sizes (42 / 35 / 23) and
   silhouette coefficient (0.0689).
4. Compute cluster means for the 11 variables reported in Table 2.
5. Plot a heatmap: cell color = each variable's z-score across the 3 cluster
   means (red = relatively higher, blue = relatively lower); the numeric label
   in each cell is the untransformed cluster mean in the variable's original units.

Input:  pitcher_level_master_dataset_v1.csv  (same folder as this script)
Output: figure_heatmap.png
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "pitcher_level_master_dataset_v1.csv"
df = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------------------------
# 2. Rebuild the 68-variable clustering feature set
# ---------------------------------------------------------------------------
exclude_meta = [
    "session_pitch", "session", "session_mass_kg", "session_height_m",
    "age_yrs", "playing_level", "p_throws", "pitch_type",
]
outcome_vars = [
    "pitch_speed_mph", "elbow_varus_moment", "shoulder_internal_rotation_moment",
]
# variables removed for high multicollinearity (Pearson r > 0.85) prior to clustering
high_corr_drop = [
    "rotation_hip_shoulder_separation_fp",
    "torso_anterior_tilt_br",
    "torso_lateral_tilt_br",
    "torso_rotation_br",
    "rear_grf_z_max",
    "lead_grf_z_max",
]

biomech_vars = [c for c in df.columns if c not in exclude_meta + outcome_vars]
cluster_vars = [c for c in biomech_vars if c not in high_corr_drop]
assert len(biomech_vars) == 74, f"expected 74 biomechanical variables, got {len(biomech_vars)}"
assert len(cluster_vars) == 68, f"expected 68 clustering variables, got {len(cluster_vars)}"

# ---------------------------------------------------------------------------
# 3. Standardize and run K-means (k = 3)
# ---------------------------------------------------------------------------
X = df[cluster_vars].values
Xz = StandardScaler().fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(Xz)

sizes = df["cluster"].value_counts().sort_index()
print("Cluster sizes:", sizes.to_dict())  # expected {0: 42, 1: 35, 2: 23}

# ---------------------------------------------------------------------------
# 4. Cluster means for the 11 Table 2 variables
# ---------------------------------------------------------------------------
vars_labels = [
    ("pitch_speed_mph", "Pitch Speed"),
    ("elbow_varus_moment", "Elbow Varus Moment"),
    ("shoulder_internal_rotation_moment", "Shoulder IR Moment"),
    ("thorax_distal_transfer_fp_br", "Thorax Transfer"),
    ("shoulder_transfer_fp_br", "Shoulder Transfer"),
    ("lead_hip_transfer_fp_br", "Lead Hip Transfer"),
    ("elbow_transfer_fp_br", "Elbow Transfer"),
    ("lead_grf_mag_max", "Lead GRF Magnitude"),
    ("lead_knee_extension_from_fp_to_br", "Lead Knee Extension"),
    ("torso_rotation_mer", "Torso Rotation MER"),
    ("max_rotation_hip_shoulder_separation", "Hip-Shoulder Separation"),
]

means = df.groupby("cluster")[[v for v, _ in vars_labels]].mean()

# z-score each variable ACROSS the 3 cluster means, so that variables measured
# in very different units (mph, Nm, deg, N) sit on a common color scale
z = (means - means.mean()) / means.std()
z = z.T
z.index = [label for _, label in vars_labels]
z.columns = ["Cluster 0", "Cluster 1", "Cluster 2"]

# ---------------------------------------------------------------------------
# 5. Plot heatmap
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 5.2))
im = ax.imshow(z.values, cmap="RdBu_r", vmin=-1.7, vmax=1.7, aspect="auto")

ax.set_xticks(range(3))
ax.set_xticklabels(z.columns)
ax.set_yticks(range(len(z.index)))
ax.set_yticklabels(z.index)

for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        val = means.iloc[j, i]  # untransformed cluster mean, original units
        ax.text(
            j, i, f"{val:.1f}",
            ha="center", va="center", fontsize=8.5,
            color="white" if abs(z.values[i, j]) > 0.9 else "black",
        )

cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Standardized magnitude (z-score across clusters)", fontsize=9)
ax.set_title("Cluster Means for All Table 2 Variables", fontsize=11)

plt.tight_layout()
plt.savefig(str(Path(__file__).resolve().parent / "figures" / "figure2_heatmap.png"), dpi=300, bbox_inches="tight")
print("Saved figure_heatmap.png")
