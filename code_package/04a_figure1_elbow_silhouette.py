"""
Reproduces Figure 1 ("Identification of pitching strategy clusters")
(A) Elbow method results for k-means clustering.
(B) Silhouette coefficients for cluster solutions ranging from k = 2 to k = 10.

Pipeline:
1. Load the pitcher-level dataset (n = 100 pitchers, 85 columns).
2. Rebuild the 68-variable K-means feature set (same as figure_heatmap.py).
3. Standardize (z-score) the 68 variables.
4. For k = 2..10, fit K-means (random_state = 42) and record:
   - inertia (within-cluster sum of squares) -> elbow method, panel A
   - silhouette coefficient -> panel B
5. Plot both curves side by side, highlighting k = 3 (the selected solution).

Input:  data/pitcher_level_master_dataset_v1.csv
Output: figure2_elbow_silhouette.png
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1-2. Load data and rebuild the 68-variable clustering feature set
# ---------------------------------------------------------------------------
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "pitcher_level_master_dataset_v1.csv"
df = pd.read_csv(DATA_PATH)

exclude_meta = [
    "session_pitch", "session", "session_mass_kg", "session_height_m",
    "age_yrs", "playing_level", "p_throws", "pitch_type",
]
outcome_vars = [
    "pitch_speed_mph", "elbow_varus_moment", "shoulder_internal_rotation_moment",
]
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
assert len(cluster_vars) == 68, f"expected 68 clustering variables, got {len(cluster_vars)}"

X = df[cluster_vars].values
Xz = StandardScaler().fit_transform(X)

# ---------------------------------------------------------------------------
# 3-4. Fit K-means for k = 2..10, record inertia and silhouette
# ---------------------------------------------------------------------------
ks = list(range(2, 11))
inertias, sils = [], []
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(Xz)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(Xz, labels))

k_selected = 3
sil_selected = sils[ks.index(k_selected)]
print(f"Selected k={k_selected}: silhouette={sil_selected:.4f}")

# ---------------------------------------------------------------------------
# 5. Plot
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(9.85, 5.0))

# Panel A: Elbow method
axes[0].plot(ks, inertias, marker="o", color="#2c3e50", linewidth=1.5, markersize=5)
axes[0].set_xlabel("Number of clusters (k)")
axes[0].set_ylabel("Within-cluster sum of squares")
axes[0].set_title("(A) Elbow method", fontsize=11, loc="left")
axes[0].axvline(x=k_selected, color="#c0392b", linestyle="--", linewidth=1, alpha=0.7)
axes[0].set_xticks(ks)
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

# Panel B: Silhouette analysis
axes[1].plot(ks, sils, marker="o", color="#2c3e50", linewidth=1.5, markersize=5)
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Silhouette coefficient")
axes[1].set_title("(B) Silhouette analysis", fontsize=11, loc="left")
axes[1].scatter([k_selected], [sil_selected], color="#c0392b", zorder=5, s=60)
axes[1].annotate(
    f"k={k_selected}\n({sil_selected:.4f})",
    xy=(k_selected, sil_selected),
    xytext=(k_selected + 0.6, sil_selected + 0.008),
    fontsize=9, color="#c0392b",
)
axes[1].set_xticks(ks)
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(str(Path(__file__).resolve().parent / "figures" / "figure1_elbow_silhouette.png"), dpi=300, bbox_inches="tight")
print("Saved figure2_elbow_silhouette.png")
