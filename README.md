# fastball-lower-body-cluster
Code and derived data: K-means clustering of fastball pitching biomechanics (OpenBiomechanics Project).  
Reproduces every table, figure, and reported statistic of the manuscript.

## Data

| File | Content | Availability |
| --- | --- | --- |
| `data/poi_metrics.csv` | Raw trial-level biomechanics (411 rows, 81 columns) | Public raw data (not redistributed here; download from OBP and place in `data/`) |
| `data/pitcher_metadata.csv` | Body mass, height, age, and playing level per pitcher | Public raw data (not redistributed here; download from OBP and place in `data/`) |
| `data/pitcher_level_master_dataset_v1.csv` | Pitcher-level analysis file (100 pitchers x 85 columns) used for all reported results | Included in `code_package.zip` |

- **Raw Data Source**: OpenBiomechanics Project, Driveline Baseball ([https://github.com/drivelineresearch/openbiomechanics](https://github.com/drivelineresearch/openbiomechanics)). Please check and cite the original license and citation terms when using the raw files.

## Run Order

```bash
pip install -r requirements.txt
./run_all.sh   # or run the scripts below sequentially from this folder

