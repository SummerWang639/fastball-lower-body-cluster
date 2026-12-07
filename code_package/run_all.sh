#!/usr/bin/env bash
# Runs the complete analysis from the package root. Step 1 is optional (rebuilds the
# pitcher-level table from raw trials and checks it against the shipped master file).
set -e
cd "$(dirname "$0")"
python 01_build_dataset.py
python 02_clustering_validity.py
python 03_statistics_tables.py
python 04a_figure1_elbow_silhouette.py
python 04b_figure2_heatmap.py
python 04c_figure3_cluster_comparison.py
