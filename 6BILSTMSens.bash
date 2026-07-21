#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --mem=9000m

module purge
module add anaconda
pip install pandas numpy scikit-learn
pip install geopandas shapely pyproj
pip install torch torchvision torchaudio
python 6BILSTMSens.py