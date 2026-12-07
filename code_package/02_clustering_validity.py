"""
Step 2 - Cluster selection, final K-means solution, validity and stability checks.

Input : data/pitcher_level_master_dataset_v1.csv
Output: results/02_cluster_assignments.csv, results/02_k_selection.csv, results/02_validity_summary.txt

Contents (manuscript Sections 2.x / 3.1)
 a. 68-variable z-scored feature matrix; PCA (descriptive only: variance explained by 20 PCs)
 b. k = 2..10: inertia, silhouette, Calinski-Harabasz, Davies-Bouldin  (K-means, seed 42, n_init 10)
 c. Final k = 3 solution
 d. Subsampling stability (1,000 x 80% without replacement; ARI vs full-sample labels)
 e. Alternative algorithms in the same space: GMM, Ward, average linkage
 f. Falsification: ARI of clusters vs handedness, level, height/age/mass tertiles
 g. Hopkins statistic (20 replications)
 h. Null simulation (100 multivariate-normal datasets with the sample covariance)
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score, adjusted_rand_score)
from common import RESULTS, SEED, N_INIT, load_clustered

df, biomech, cluster_vars, X = load_clustered()
out = []
def log(s=""):
    print(s); out.append(s)

# a. PCA (descriptive) -------------------------------------------------------
pca = PCA(n_components=20, random_state=SEED).fit(X)
log(f"a. Variance explained by first 20 PCs: {pca.explained_variance_ratio_.sum()*100:.1f}%")

# b. k selection -------------------------------------------------------------
rows = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=SEED, n_init=N_INIT).fit(X)
    rows.append(dict(k=k, inertia=km.inertia_,
                     silhouette=silhouette_score(X, km.labels_),
                     calinski_harabasz=calinski_harabasz_score(X, km.labels_),
                     davies_bouldin=davies_bouldin_score(X, km.labels_)))
ks = pd.DataFrame(rows).round(4)
ks.to_csv(RESULTS / "02_k_selection.csv", index=False)
log("\nb. k selection\n" + ks.to_string(index=False))

# c. final solution ----------------------------------------------------------
labels = df["cluster"].values
df[["session", "cluster"]].to_csv(RESULTS / "02_cluster_assignments.csv", index=False)
log(f"\nc. Cluster sizes: {np.bincount(labels).tolist()}  silhouette = {silhouette_score(X, labels):.4f}")

# d. subsampling stability -----------------------------------------------------
rng = np.random.default_rng(SEED)
n = len(X); m = int(round(0.8 * n)); aris = []
for _ in range(1000):
    idx = rng.choice(n, m, replace=False)
    sub = KMeans(n_clusters=3, random_state=SEED, n_init=N_INIT).fit(X[idx]).labels_
    aris.append(adjusted_rand_score(labels[idx], sub))
aris = np.array(aris)
log(f"\nd. Subsampling ARI: mean = {aris.mean():.2f}, SD = {aris.std(ddof=1):.2f}, "
    f"ARI>0.5: {np.mean(aris>0.5)*100:.1f}%, ARI>0.75: {np.mean(aris>0.75)*100:.1f}%")

# e. alternative algorithms ---------------------------------------------------
gmm = GaussianMixture(n_components=3, covariance_type="full", n_init=10, random_state=SEED).fit(X)
g_lab = gmm.predict(X)
log(f"\ne. GMM: silhouette = {silhouette_score(X, g_lab):.3f}, sizes = {np.bincount(g_lab).tolist()}")
for link in ("ward", "average"):
    lab = AgglomerativeClustering(n_clusters=3, linkage=link).fit_predict(X)
    s = silhouette_score(X, lab)
    log(f"   {link}: silhouette = {s:.3f}, sizes = {np.bincount(lab).tolist()}")

# f. falsification --------------------------------------------------------------
log("\nf. Falsification (ARI between clusters and covariates)")
cov = {"throwing hand": df["p_throws"], "playing level": df["playing_level"]}
for name, col in [("height", "session_height_m"), ("age", "age_yrs"), ("body mass", "session_mass_kg")]:
    cov[f"{name} tertile"] = pd.qcut(df[col], 3, labels=False, duplicates="drop")
for name, v in cov.items():
    log(f"   {name:<18s} ARI = {adjusted_rand_score(labels, pd.factorize(v)[0]):.2f}")
mass = df.groupby("cluster")["session_mass_kg"].mean().round(1).to_dict()
log(f"   mean body mass by cluster (kg): {mass}")

# g. Hopkins statistic ----------------------------------------------------------
def hopkins(Z, frac=0.1, rng=None):
    n, d = Z.shape; m = max(1, int(frac * n))
    tree = cKDTree(Z)
    samp = Z[rng.choice(n, m, replace=False)]
    u = tree.query(samp, k=2)[0][:, 1]                       # nearest *other* real point
    rnd = rng.uniform(Z.min(0), Z.max(0), size=(m, d))
    w = tree.query(rnd, k=1)[0]
    return w.sum() / (w.sum() + u.sum())
H = np.array([hopkins(X, rng=np.random.default_rng(i)) for i in range(20)])
log(f"\ng. Hopkins statistic: mean = {H.mean():.2f}, SD = {H.std(ddof=1):.2f} (20 replications, 10% sample)")

# h. null simulation --------------------------------------------------------------
# 100 null datasets (n = 100, multivariate normal, sample covariance of the real data)
N_NULL = 100
rng = np.random.default_rng(SEED)
S = np.cov(X, rowvar=False)
nulls = [rng.multivariate_normal(np.zeros(X.shape[1]), S, size=X.shape[0]) for _ in range(N_NULL)]
log(f"\nh. Null (same covariance, {N_NULL} datasets) vs real silhouette")
null_rows = []
for k in range(2, 11):
    sc = np.array([silhouette_score(Z, KMeans(n_clusters=k, random_state=SEED, n_init=N_INIT).fit(Z).labels_)
                   for Z in nulls])
    real = ks.loc[ks.k == k, "silhouette"].item()
    null_rows.append(dict(k=k, real=real, null_mean=sc.mean(), null_sd=sc.std(ddof=1),
                          pct_null_ge_real=np.mean(sc >= real) * 100))
    log(f"   k={k}: real {real:.3f} | null {sc.mean():.3f} (SD {sc.std(ddof=1):.3f}) | null >= real in {np.mean(sc>=real)*100:.0f}%")
pd.DataFrame(null_rows).round(4).to_csv(RESULTS / "02_null_simulation.csv", index=False)

(RESULTS / "02_validity_summary.txt").write_text("\n".join(out))
