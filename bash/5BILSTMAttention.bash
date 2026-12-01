#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --mem=16000m

set -e
module purge
module add anaconda
python -m pip install "pandas>=2.0" numpy scikit-learn "geopandas>=1.0" shapely pyproj torch matplotlib
python -u "$SLURM_SUBMIT_DIR/5BILSTMAttention.py" "$@"
