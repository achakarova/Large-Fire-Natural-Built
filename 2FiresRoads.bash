#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --mem=9000m

module purge
module add anaconda
pip install geopandas
pip install shapely
pip install rasterio
pip install geopandas
pip install scipy
pip install pyproj
python 2FiresRoads.py