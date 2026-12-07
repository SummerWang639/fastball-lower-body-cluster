"""
Step 3 - Statistical analysis and manuscript tables 1-5.

Input : data/pitcher_level_master_dataset_v1.csv
Output: results/table1_participants.csv        Table 1
        results/anova_all_variables.csv        71-variable ANOVA (unadjusted, BH-FDR, Bonferroni,
                                               eta^2, Levene, Welch, power)  -> Table 2 / Section 3.2
        results/table2_cluster_characteristics.csv
        results/tukey_cluster0_vs_cluster2.csv Section 3.4 / Figure 3 statistics (Tukey HSD, Cohen's d)
        results/table3_mechanical_efficiency.csv
        results/table4_velocity_adjusted_regression.csv
        results/table5_adjusted_means.csv
        results/predictive_utility_cluster_vs_pca.csv
        results/03_summary.txt
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import FTestAnovaPower
import statsmodels.formula.api as smf
from common import RESULTS, SEED, OUTCOMES, load_clustered

df, biomech, cluster_vars, X = load_clustered()
out = []
def log(s=""):
    print(s); out.append(s)

# ---- Table 1 --------------------------------------------------------------------
t1_vars = {"Age (yrs)": "age_yrs", "Height (m)": "session_height_m", "Mass (kg)": "session_mass_kg",
           "Pitch Velocity (mph)": "pitch_speed_mph", "Elbow Varus Moment (Nm)": "elbow_varus_moment",
           "Shoulder IR Moment (Nm)": "shoulder_internal_rotation_moment"}
t1 = pd.DataFrame({"Variable": list(t1_vars),
                   "Mean": [df[v].mean() for v in t1_vars.values()],
                   "SD": [df[v].std() for v in t1_vars.values()]}).round(2)
t1.to_csv(RESULTS / "table1_participants.csv", index=False)
log("Table 1\n" + t1.to_string(index=False))

# ---- ANOVA over 71 variables ---------------------------------------------------------
vars71 = OUTCOMES + cluster_vars
n_g = df.groupby("cluster").size().values
n_h = stats.hmean(n_g)
rows = []
for v in vars71:
    g = [df.loc[df.cluster == k, v].values for k in range(3)]
    F, p = stats.f_oneway(*g)
    ssb = sum(len(a) * (a.mean() - df[v].mean()) ** 2 for a in g)
    sst = ((df[v] - df[v].mean()) ** 2).sum()
    eta2 = ssb / sst
    lev_p = stats.levene(*g).pvalue
    f_eff = np.sqrt(eta2 / (1 - eta2))
    power = FTestAnovaPower().power(effect_size=f_eff, nobs=3 * n_h, alpha=0.05, k_groups=3)
    # Welch ANOVA (unequal variances)
    k = 3; w = np.array([len(a) / a.var(ddof=1) for a in g]); m = np.array([a.mean() for a in g])
    mw = (w * m).sum() / w.sum()
    A = (w * (m - mw) ** 2).sum() / (k - 1)
    lam = sum((1 - w[i] / w.sum()) ** 2 / (len(g[i]) - 1) for i in range(k))
    B = 1 + 2 * (k - 2) / (k ** 2 - 1) * lam
    Fw = A / B; dfw = (k ** 2 - 1) / (3 * lam)
    pw = stats.f.sf(Fw, k - 1, dfw)
    rows.append(dict(variable=v, F=F, p_unadj=p, eta2=eta2, levene_p=lev_p,
                     welch_F=Fw, welch_p=pw, power=power))
an = pd.DataFrame(rows)
an["p_BH"] = multipletests(an.p_unadj, method="fdr_bh")[1]
an["p_Bonferroni"] = multipletests(an.p_unadj, method="bonferroni")[1]
an.to_csv(RESULTS / "anova_all_variables.csv", index=False)
log(f"\nANOVA: {len(an)} variables | p<0.05 unadjusted: {(an.p_unadj<.05).sum()} | "
    f"BH<0.05: {(an.p_BH<.05).sum()} | Bonferroni<0.05: {(an.p_Bonferroni<.05).sum()}")
log(f"Levene p<0.05 for {(an.levene_p<.05).sum()} variables; Welch p<0.05 among them: "
    f"{((an.levene_p<.05)&(an.welch_p<.05)).sum()}")
log(f"Power: median {an.power.median():.2f}; share >=0.80: {(an.power>=.8).mean()*100:.1f}%; "
    f"harmonic n = {n_h:.1f}")
# smallest eta^2 with 80 % power
grid = np.linspace(0.01, 0.3, 600)
pw80 = next(e for e in grid if FTestAnovaPower().power(effect_size=np.sqrt(e/(1-e)), nobs=3*n_h,
                                                       alpha=.05, k_groups=3) >= .8)
log(f"Smallest eta^2 with >=80% power: {pw80:.3f}")

t2_vars = {"Pitch Velocity": "pitch_speed_mph", "Elbow Varus Moment": "elbow_varus_moment",
           "Shoulder IR Moment": "shoulder_internal_rotation_moment",
           "Thorax Transfer": "thorax_distal_transfer_fp_br", "Shoulder Transfer": "shoulder_transfer_fp_br",
           "Lead Hip Transfer": "lead_hip_transfer_fp_br", "Elbow Transfer": "elbow_transfer_fp_br",
           "Lead GRF Magnitude": "lead_grf_mag_max", "Lead Knee Extension": "lead_knee_extension_from_fp_to_br",
           "Torso Rotation MER": "torso_rotation_mer",
           "Hip-Shoulder Separation": "max_rotation_hip_shoulder_separation"}
missing = [v for v in t2_vars.values() if v not in df.columns]
if missing:
    log(f"NOTE: Table 2 column names not found, edit t2_vars: {missing}")
else:
    rows = []
    for lab, v in t2_vars.items():
        r = {"Variable": lab}
        for k in range(3):
            s = df.loc[df.cluster == k, v]
            r[f"Cluster {k}"] = f"{s.mean():.2f} ± {s.std():.2f}"
        a = an.set_index("variable").loc[v]
        r["p_unadj"] = a.p_unadj; r["p_Bonferroni"] = a.p_Bonferroni; r["eta2"] = round(a.eta2, 3)
        r["power"] = round(a.power, 3)
        rows.append(r)
    t2 = pd.DataFrame(rows); t2.to_csv(RESULTS / "table2_cluster_characteristics.csv", index=False)
    log("\nTable 2\n" + t2.to_string(index=False))

    # ---- Tukey HSD + Cohen's d, Cluster 0 vs 2 --------------------------------------
    rows = []
    for lab, v in t2_vars.items():
        g = [df.loc[df.cluster == k, v].values for k in range(3)]
        p = stats.tukey_hsd(*g).pvalue[0, 2]
        a, b = g[0], g[2]
        sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
        rows.append(dict(variable=lab, mean_c0=a.mean(), mean_c2=b.mean(), tukey_p=p,
                         cohens_d=(b.mean() - a.mean()) / sp))
    tk = pd.DataFrame(rows).round(4); tk.to_csv(RESULTS / "tukey_cluster0_vs_cluster2.csv", index=False)
    log("\nTukey HSD, Cluster 0 vs 2 (d > 0 means Cluster 2 higher)\n" + tk.to_string(index=False))

# ---- Table 3 mechanical efficiency ----------------------------------------------------
d3 = df.copy()
d3["elbow_eff"] = d3.pitch_speed_mph / d3.elbow_varus_moment
d3["shoulder_eff"] = d3.pitch_speed_mph / d3.shoulder_internal_rotation_moment
mm = lambda s: (s - s.min()) / (s.max() - s.min())
d3["combined_eff"] = mm(d3.elbow_eff) * mm(d3.shoulder_eff)       # product of min-max normalised ratios
t3 = d3.groupby("cluster").agg(Velocity=("pitch_speed_mph", "mean"), Elbow_Efficiency=("elbow_eff", "mean"),
                               Shoulder_Efficiency=("shoulder_eff", "mean"),
                               Combined_Efficiency=("combined_eff", "mean")).round(4)
t3.to_csv(RESULTS / "table3_mechanical_efficiency.csv")
log("\nTable 3\n" + t3.to_string())

# ---- Table 4 / 5: velocity-adjusted OLS ------------------------------------------------
df["cl"] = df.cluster.astype("category")
rows5, rows4 = [], []
for out_name, lab in [("elbow_varus_moment", "Elbow"), ("shoulder_internal_rotation_moment", "Shoulder")]:
    mod = smf.ols(f"{out_name} ~ pitch_speed_mph + C(cl, Treatment(0))", data=df).fit()
    ci = mod.conf_int()
    names = {"pitch_speed_mph": "Pitch velocity", "C(cl, Treatment(0))[T.1]": "Cluster 1",
             "C(cl, Treatment(0))[T.2]": "Cluster 2"}
    for term, nm in [(t, names[t]) for t in ["pitch_speed_mph", "C(cl, Treatment(0))[T.1]", "C(cl, Treatment(0))[T.2]"]]:
        rows4.append(dict(Outcome=lab, Predictor=nm, beta=mod.params[term],
                          CI_low=ci.loc[term, 0], CI_high=ci.loc[term, 1], p=mod.pvalues[term]))
    grid = pd.DataFrame({"pitch_speed_mph": df.pitch_speed_mph.mean(), "cl": pd.Categorical([0, 1, 2])})
    rows5.append(dict(Outcome=lab, **{f"Cluster {k}": v for k, v in enumerate(mod.predict(grid))}))
t4 = pd.DataFrame(rows4).round(3); t5 = pd.DataFrame(rows5).round(2)
t4.to_csv(RESULTS / "table4_velocity_adjusted_regression.csv", index=False)
t5.to_csv(RESULTS / "table5_adjusted_means.csv", index=False)
log("\nTable 4\n" + t4.to_string(index=False)); log("\nTable 5\n" + t5.to_string(index=False))

# ---- Predictive utility: clusters vs 20 continuous PCs -----------------------------------
pcs = pd.DataFrame(PCA(n_components=20, random_state=SEED).fit_transform(X),
                   columns=[f"PC{i+1}" for i in range(20)], index=df.index)
rows = []
for out_name in ["elbow_varus_moment", "shoulder_internal_rotation_moment"]:
    d = pd.concat([df[[out_name, "cl", "pitch_speed_mph"]], pcs], axis=1)
    mc = smf.ols(f"{out_name} ~ pitch_speed_mph + C(cl)", data=d).fit()      # cluster dummies + velocity
    mp = smf.ols(f"{out_name} ~ pitch_speed_mph + " + " + ".join(pcs.columns), data=d).fit()  # 20 PCs + velocity
    rows.append(dict(outcome=out_name, adjR2_cluster=mc.rsquared_adj, AIC_cluster=mc.aic,
                     adjR2_20PC=mp.rsquared_adj, AIC_20PC=mp.aic))
pu = pd.DataFrame(rows).round(3); pu.to_csv(RESULTS / "predictive_utility_cluster_vs_pca.csv", index=False)
log("\nPredictive utility (cluster dummies vs 20 PCs)\n" + pu.to_string(index=False))

(RESULTS / "03_summary.txt").write_text("\n".join(out))
