# Large-Fire-Natural-Built
Predicting Large Fire Risk Using the Natural and Built Environment

## Packages used
pip install pandas numpy scikit-learn geopandas shapely pyproj torch torchvision torchaudio matplotlib seaborn

## Data Sources
- `ca_fire_data.csv`: All fire events in California, 1992-2020.
   -  Source: Short, Karen C. 2022. Spatial wildfire occurrence data for the United States, 1992-2020 [FPA_FOD_20221014]. 6th Edition. Fort Collins, CO: Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2013-0009.6
- GridMet: Daily high-spatial resolution (~4-km, 1/24th degree) surface meteorological data covering the contiguous US.
    - Variables: pr, sph, bi, energy release component (erc), 100‑hour and 1000‑hour dead fuel moisture (fm100, fm1000), potential evapotranspiration (pet), maximum and minimum relative humidity (rmax, rmin), maximum and minimum temperature (tmmx, tmmn), wind speed (vs), and vapor pressure deficit (vpd)
    - Source: Abatzoglou, J.T. (2013). Development of gridded surface meteorological data for ecological applications and modelling. International Journal of Climatology, 33(1), 121‑131. https://doi.org/10.1002/joc.3413
- Roads:
    - Arizona All Road Network: https://azgeo-open-data-agic.hub.arcgis.com/datasets/azgeo::adot-2024-highway-performance-monitoring-system-hpms-roadway-data/about?layer=6
    - California All Public Roads: https://gisdata-caltrans.opendata.arcgis.com/datasets/2d56e65de89c418780056651640291e8_0/about
    - Nevada Statewide: https://geohub-ndot.hub.arcgis.com/datasets/NDOT::ownershipmaintenance-1/about
    - Nevada Highway System: https://geohub-ndot.hub.arcgis.com/datasets/NDOT::nhs-2/about
    - Oregon All Public Roads: https://geohub.oregon.gov/datasets/oregon-geo::all-public-roads/about
    - BLM Roads: https://gbp-blm-egis.hub.arcgis.com/datasets/BLM-EGIS::blm-natl-gtlf-limited-public-motorized-roads/about
    - National Forest System: https://data-usfs.hub.arcgis.com/datasets/usfs::national-forest-system-roads-feature-layer/about
- Population: Global Human Settlement (GHS) Population Grid. Resolutions: 100 m and 1 km. Epochs: All 1990-2020. Tiles: R4_C8, R4_C9, R5_C8, R5_C9, R6_C8
    - Source: Pesaresi, M., et al. (2023). GHS‑POP R2023A – GHS population grid multitemporal (1975‑2030). European Commission, Joint Research Centre. https://ghsl.jrc.ec.europa.eu/

## Data Processing
1. **Weather** (`1FiresWeather.py`): To be ran after `gridmetter`, `read_gridmet_data` and `create_gridcell_shapefiles`. Joins fires to counties using spatial join, then reads the previously created daily county‑level GridMet CSVs. It extracts the weather value on the discovery date (var) for each fire + the sum of the previous 7 days (var_week_prior). Outputs `fires_with_weather.csv`
2. **Roads** (`2FiresRoads.py`): Loads state + federal road shapefiles (USFS, BLM, CA, OR, NV, AZ) and computes the distance to nearest road (in km) for every fire using spatial join nearest. Outputs `fires_with_weather_roads.csv`
3. **GHS Download** (`3DownloadGHS.py`): Downloads GHS population tiles (100m and 1km resolution) for the needed epochs (1990-2020). Outputs saved in the folder `GHS_Population`
4. **Population** (`4FiresPop.py`): Creates seamless mosaics from downloaded GHS tiles (100m + 1km) for each epoch (1990‑2020). For each fire, extracts population density at ignition point and calculates Euclidean distance to the nearest urban, suburban, low‑density, and rural settlement using a ring‑search. Outputs `fires_with_weather_roads_pop.csv`
5. **BiLSTM** (`5BILSTM.py`): Trains Bidirectional LSTM model on the optimal weather window (10 days before + 3 days after), shows Accuracy, Precision, Recall, F1, and Confusion Matrix.
6. **Sensitivity Testing** (`6BILSTMSens.py`): The sensitivity testing for many combinations of before/after ignition days. Runs for 9+ hours. Bash file is on a CPU and that could be changed later. Generates csv used for plotting.
7. **Plots** (`7BILSTMPlot.py`): Heatmaps, line plots by F1 and Accuracy from the sensitivity testing results.

## Methodology
1. **Classification**: LARGE_FIRE = 1 and FIRE_SIZE >= 100 acres
2. **Static Features**: Road distances (public, highway, USFS, BLM), population density, distances to urban/suburban/rural areas (100m & 1km), and concurrent large fires (state/county level) as a proxy for resource strain.
3. **Temporal Features**: Daily sequences of 13 weather variables (GridMet) for 10 days before and 3 days after ignition (Most optimal)
4. **Balancing**: Undersampled small fires to 1.5X large fires, in order to fix the dataset's 2% class imbalance
5. **Model**: Bidirectional LSTM from PyTorch. Processes weather sequences, static features, and outputs a probability of the fire becoming large!
