Code and data: K-means clustering of fastball pitching biomechanics (OpenBiomechanics Project)
Reproduces every table, figure and reported statistic of the manuscript (Paper 1 of a series).

Data
File	Content
data/poi_metrics.csv	Raw trial-level biomechanics (411 fastball trials, 100 pitchers, 81 columns), unmodified copy from the OpenBiomechanics Project GitHub repository.
data/pitcher_metadata.csv	Body mass, height, age and playing level per pitcher (OBP metadata file).
data/pitcher_level_master_dataset_v1.csv	Pitcher-level analysis file (100 pitchers x 85 columns) used for all reported results.
Source: OpenBiomechanics Project, Driveline Baseball (https://github.com/drivelineresearch/openbiomechanics). Please check and cite the original licence/citation terms when redistributing the raw files.

Run order

pip install -r requirements.txt
./run_all.sh            # or run the scripts below one by one from this folder
Script	Purpose	Main outputs (results/, figures/)
01_build_dataset.py	Raw trials -> one row per pitcher (trial means) + metadata; checks identity with the master file (100/100 pitchers match)	pitcher_level_dataset_rebuilt.csv, 01_rebuild_check.txt
02_clustering_validity.py	74 -> 68 variables, z-scores, k = 2-10 indices, final K-means (k = 3), subsampling stability, GMM / Ward / average linkage, falsification ARIs, Hopkins, null simulation	02_*.csv/txt
03_statistics_tables.py	Table 1-5, 71-variable ANOVA with BH-FDR/Bonferroni, eta-squared, Levene/Welch, power, Tukey HSD + Cohen's d (Cluster 0 vs 2), cluster vs 20-PC regression benchmark	table*.csv, anova_all_variables.csv, tukey_*.csv, 03_summary.txt
04a/b/c_*.py	Figures 1-3 (300 dpi)	figures/*.png
common.py holds the shared settings: K-means with k = 3, random_state = 42, n_init = 10; the 68-variable list is
the 74 biomechanical variables minus six highly correlated ones (|r| > 0.85, listed in common.py).

Notes
All stochastic steps use fixed seeds (SEED = 42). Results were produced with the package versions in requirements.txt; K-means labels can differ in other versions/platforms.
Principal components are used here only as a continuous-predictor benchmark (Section "Predictive Utility") and for the variance-explained figure; no clustering is performed in PCA space.
Incomplete trials (25 missing variables) are removed when the pitcher keeps at least two complete trials (1370_1, 2857_4, 2923_1, 2923_2); pitcher 2919 has one complete trial, so all five of his trials are kept (see 01_build_dataset.py).

目录

