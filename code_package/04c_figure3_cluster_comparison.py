"""
Reproduces Figure 3 (Cluster 0 vs. Cluster 2 mechanistic comparison, Section 3.4).

Panel A: joint loading (elbow varus moment, shoulder internal rotation moment; Nm)
Panel B: kinematics (torso rotation at MER, hip-shoulder separation; deg)
Bars = cluster mean, error bars = SD, dots = individual pitchers.
Brackets show Tukey HSD p-values (Cluster 0 vs. Cluster 2, family-wise error
controlled across the three cluster pairs within each variable) and Cohen's d.

Input:  data/pitcher_level_master_dataset_v1.csv
Output: figure3_cluster_comparison.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1. Load data and reproduce K-means (k = 3, random_state = 42) --------------
df = pd.read_csv(Path(__file__).resolve().parent / "data" / "pitcher_level_master_dataset_v1.csv")
exclude_meta = ["session_pitch", "session", "session_mass_kg", "session_height_m",
                "age_yrs", "playing_level", "p_throws", "pitch_type"]
outcome_vars = ["pitch_speed_mph", "elbow_varus_moment", "shoulder_internal_rotation_moment"]
high_corr_drop = ["rotation_hip_shoulder_separation_fp", "torso_anterior_tilt_br",
                  "torso_lateral_tilt_br", "torso_rotation_br", "rear_grf_z_max", "lead_grf_z_max"]
cluster_vars = [c for c in df.columns
                if c not in exclude_meta + outcome_vars + high_corr_drop]
assert len(cluster_vars) == 68
Xz = StandardScaler().fit_transform(df[cluster_vars].values)
df["cluster"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(Xz)
print("Cluster sizes:", df["cluster"].value_counts().sort_index().to_dict())  # {0: 42, 1: 35, 2: 23}

# 2. Statistics ---------------------------------------------------------------
def stats_0v2(v):
    g = [df.loc[df.cluster == k, v].values for k in range(3)]
    p = stats.tukey_hsd(*g).pvalue[0, 2]
    a, b = g[0], g[2]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return g, p, (b.mean() - a.mean()) / sp

def p_label(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" + (" (ns)" if p >= 0.05 else "")

panels = [
    ("A. Joint loading", "Moment (Nm)",
     [("elbow_varus_moment", "Elbow varus\nmoment"),
      ("shoulder_internal_rotation_moment", "Shoulder internal\nrotation moment")]),
    ("B. Kinematics", "Angle (deg)",
     [("torso_rotation_mer", "Torso rotation\nat MER"),
      ("max_rotation_hip_shoulder_separation", "Hip-shoulder\nseparation")]),
]
C0, C2 = "#2c7fb8", "#f28e2b"

# 3. Plot ---------------------------------------------------------------------
plt.rcParams.update({"font.size": 10.5, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8))
rng = np.random.default_rng(0)
w = 0.34
for ax, (title, ylab, items) in zip(axes, panels):
    top = 0
    for i, (v, lab) in enumerate(items):
        g, p, d = stats_0v2(v)
        for off, k, col in ((-w / 2, 0, C0), (w / 2, 2, C2)):
            vals = g[k]
            ax.bar(i + off, vals.mean(), w, color=col, alpha=0.85, zorder=2,
                   label=("Cluster 0 (Power-Dominant)" if k == 0 else "Cluster 2 (Lower-Body-Dominant)") if i == 0 else None)
            ax.errorbar(i + off, vals.mean(), yerr=vals.std(ddof=1), color="black", capsize=3, lw=1, zorder=3)
            ax.scatter(i + off + rng.uniform(-w / 4, w / 4, len(vals)), vals, s=7, color="black", alpha=0.35, zorder=4)
        y = max(g[0].max(), g[2].max()) * 1.04
        ax.plot([i - w / 2, i - w / 2, i + w / 2, i + w / 2], [y, y * 1.015, y * 1.015, y], color="black", lw=1)
        ax.text(i, y * 1.02, f"{p_label(p)}, d = {abs(d):.2f}", ha="center", va="bottom", fontsize=8.5)
        top = max(top, y * 1.12)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([lab for _, lab in items])
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylim(0, top * 1.05)
    ax.spines[["top", "right"]].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.05, 1, 1))
plt.savefig(str(Path(__file__).resolve().parent / "figures" / "figure3_cluster_comparison.png"), dpi=300, bbox_inches="tight")
print("Saved figure3_cluster_comparison.png")
