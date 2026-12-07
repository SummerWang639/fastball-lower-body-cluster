"""
Step 1 - Build the pitcher-level dataset from the raw trial-level OBP file.

Input : data/poi_metrics.csv        (OpenBiomechanics Project, trial level, fastballs)
        data/pitcher_metadata.csv   (mass, height, age, level; from the OBP metadata file)
Output: results/pitcher_level_dataset_rebuilt.csv
        results/01_rebuild_check.txt (comparison with the shipped master dataset)

Rules (these reproduce the master dataset for all 100 pitchers)
 * Empty rows (no session ID, 3 rows) are dropped.
 * Trial 1370_1 is excluded (it lacks 25 kinematic columns that the other trials of that pitcher
   have; this exclusion was made when the master file was first built - AUTHOR: please state the
   reason you used). Trials 2919_2..5 also lack those 25 columns but were kept, so their means
   use the available trials per column.
 * Each pitcher's value = mean over his retained trials (missing values skipped);
   session_pitch = number of retained trials.
 * Metadata are merged on 'session'.
The analysis scripts (02-04) read data/pitcher_level_master_dataset_v1.csv, the exact file used
for the manuscript, so every number is reproducible even without this step.
"""
import numpy as np
import pandas as pd
from common import DATA, RESULTS, MASTER

EXCLUDED_TRIALS = ["1370_1"]

raw = pd.read_csv(DATA / "poi_metrics.csv")
print("raw trials:", len(raw), "| pitchers:", raw.session.nunique())

valid = raw.dropna(subset=["session"])
valid = valid[~valid.session_pitch.isin(EXCLUDED_TRIALS)].copy()
print("trials removed (empty rows + explicit exclusions):", len(raw) - len(valid))

num_cols = [c for c in valid.select_dtypes("number").columns if c not in ("session",)]
num_cols = [c for c in num_cols if c != "session_pitch"]
agg = valid.groupby("session")[num_cols].mean()
agg.insert(0, "session_pitch", valid.groupby("session").size())
agg["p_throws"] = valid.groupby("session")["p_throws"].first()
agg["pitch_type"] = valid.groupby("session")["pitch_type"].first()
agg = agg.reset_index()

meta = pd.read_csv(DATA / "pitcher_metadata.csv")
out = agg.merge(meta, on="session", how="left", validate="1:1")
out.to_csv(RESULTS / "pitcher_level_dataset_rebuilt.csv", index=False)
print("rebuilt dataset:", out.shape)

# ---- compare with the shipped master dataset ----
m = pd.read_csv(MASTER).set_index("session")
r = out.set_index("session")
cols = [c for c in num_cols if c in m.columns]
diff = (r.loc[m.index, cols] - m[cols]).abs()
bad = diff.gt(1e-3)
lines = [f"pitchers identical to master (all {len(cols)} numeric columns, tol 1e-3): "
         f"{int((~bad.any(axis=1)).sum())}/{len(m)}"]
for pid in bad.index[bad.any(axis=1)]:
    lines.append(f"  pitcher {pid}: {int(bad.loc[pid].sum())} columns differ")
(RESULTS / "01_rebuild_check.txt").write_text("\n".join(lines))
print("\n".join(lines))
