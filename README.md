# Large-Fire-Natural-Built

Predicting Large Fire Risk Using the Natural and Built Environment

This project combines historical California wildfire records with county-level weather, distances to roads, population density and settlement proximity. A bidirectional LSTM (BiLSTM) classifies whether a recorded fire exceeds 100 acres. Weather-window sensitivity tests examine how the amount of weather information before and after ignition affects classification performance.

## 1. Data

- **Fire records:** `ca_fire_data.csv` contains `FIRE_NAME`, `FIRE_YEAR`, `DISCOVERY_DATE`, `CONT_DATE`, `FIRE_SIZE`, `LATITUDE`, `LONGITUDE` and `geometry` (WGS84 point WKT). Fire size is measured in acres. The county join creates `GEOID`.
- **Weather:** `WeatherData/` contains county folders named by state FIPS and county name (e.g., `06_Los Angeles`). Each variable CSV contains dates in the first column and daily county-aggregated values in the second column. Include all 13 weather variables listed under Data Sources and sufficient dates for the selected weather window.
- **County boundaries:** `Shapefiles/cb_2018_us_county_500k/cb_2018_us_county_500k.shp`, with `STATEFP`, `NAME` and `GEOID` fields.
- **Road networks:** `Shapefiles/Roads/` contains the road shapefiles and their companion `.dbf`, `.shx` and `.prj` files. Use the filenames specified in `1FiresWeatherRoads.py`; California and Arizona require `RouteId` and `RouteNameS`, respectively.
- **Population:** `GHS_Population/` contains individual downloaded TIFF tiles. `GHS_Mosaics/` contains the merged rasters created by `2FiresPop.py`.

The commands below use short script names. On SLURM, submit them from the folder containing the Python scripts using `sbatch bash/<filename>.bash` followed by any arguments. Complete each required stage before running a dependent stage.

## 2. Weather and roads — `1FiresWeatherRoads.py`

The weather stage joins ignition points to county polygons and attaches ignition-day weather and the sum of the preceding seven days for all 13 variables. Missing weather dates remain missing. The road stage combines public roads and highways from California, Arizona, Nevada and Oregon, along with USFS and BLM roads. It projects geometry to EPSG:5070 and calculates four nearest-road distances in kilometers.

**Inputs:** `ca_fire_data.csv`, county and road shapefiles, `WeatherData/`.

**Outputs:** `fires_with_weather.csv`, `fires_with_weather_roads.csv`.

### Command-line arguments

**Weather and roads:** Run both stages in order (default).

```bash
bash 1FiresWeatherRoads.bash
```

Available arguments for partial runs: `--weather-only`, `--roads-only` (choose one).

## 3. GHS population — `2FiresPop.py`

### Downloading and merging

GHS-POP R2023A tiles are downloaded from the European Commission's JRC server and extracted into `GHS_Population/`. The script uses five tiles (`R4_C8`, `R4_C9`, `R5_C8`, `R5_C9`, `R6_C8`), two resolutions (100 m and 1 km) and seven epochs (1990–2020, every five years). Rasterio merges the tiles into `GHS_Mosaics/`, for example `GHS_POP_2020_100m_mosaic.tif`. Existing tiles and mosaics are reused. New mosaics require all five tiles and are written in chunks to reduce memory use.

### Population features

Each fire is assigned to the closest GHS epoch. Ignition coordinates are transformed from WGS84 to Mollweide (ESRI:54009). Population density is calculated from raster population counts and cell area. An expanding-square search finds cells exceeding the urban (1,500), suburban (300), low-density (50) and rural (10 people/km²) thresholds.

The search uses strict `>` thresholds and `MAX_K = 800`. Distances are in kilometers; a missing value is returned when no qualifying cell is found. The search returns the nearest qualifying cell within the first successful square, rather than guaranteeing the global Euclidean nearest cell. Raster nodata is treated as zero.

**Inputs:** `fires_with_weather_roads.csv` and GHS population tiles or mosaics (unless downloading).

**Outputs:** `GHS_Population/` (downloads), `GHS_Mosaics/` (merged rasters), `fires_with_weather_roads_pop.csv` (fire features).

### Command-line arguments

**Population:** Merge available tiles and calculate population features (default).

```bash
bash 2FiresPop.bash
```

Available arguments: `--download` (download, merge and extract), `--download-only` (download tiles), `--mosaic-only` (merge tiles), `--download --mosaic-only` (download and merge), `--download-epochs 1995 2025` (select epochs for download-only or mosaic-only runs).

Selected epochs must be five-year intervals from 1975 to 2030. The fire feature extraction uses 1990–2020. Download-only and mosaic-only runs do not require the fire CSV.

## 4. BiLSTM model — `3BILSTM.py`

The model uses 13 daily weather variables and 15 static features (road distances, settlement distances, population density and concurrent large-fire counts). Each weather sequence contains ten days before ignition, ignition day and three days after ignition. Fires exceeding 100 acres are labeled large.

Incomplete records are removed, small fires are undersampled to 1.5 times the number of large fires, and the sampled records are split chronologically: training before 2018 and testing from 2018 onward. Weather and static scalers are fitted on training data only.

The BiLSTM has 64 hidden units in each direction and a 32-unit fully connected layer. Training uses 50 epochs, Adam, binary cross entropy, batch size 128 and learning rate 0.001. The classification threshold is 0.5.

**Inputs:** `fires_with_weather_roads_pop.csv`, `WeatherData/` and the county shapefile.

**Outputs:** Accuracy, precision, recall, F1 and confusion matrix in the terminal or SLURM log.

### Running the model

**Train and evaluate:** Train the BiLSTM and report its performance.

```bash
bash 3BILSTM.bash
```

Available arguments: None; model settings are defined in the Python script.

Metrics describe the undersampled test population, and scores are not calibrated to natural fire prevalence. Predictions are conditional on ignition. Observed post-ignition weather and concurrent large-fire counts based on recorded final fire size and containment dates are not necessarily available at ignition time.

## 5. Weather-window sensitivity — `4BILSTMSens.py`

A separate BiLSTM is trained for each combination of pre-ignition windows (1, 3, 5, 7, 10, 14, 21, 30, 45 and 60 days) and post-ignition windows (0, 1, 2, 3, 5, 7, 10, 14, 21 and 30 days). Ignition day is always included. Each combination trains for 25 epochs, so the full sweep may take many hours.

**Inputs:** Same data as `3BILSTM.py`, or the sensitivity results CSV for plot-only mode. The sensitivity experiment does not require a completed baseline training run.

**Outputs:** `sensitivity_window_results_extended.csv`, F1 and accuracy heatmaps and line plots (six figures in total).

### Command-line arguments

**Train and plot:** Run the sensitivity sweep and generate figures (default).

```bash
bash 4BILSTMSens.bash
```

Available arguments for partial runs: `--train-only`, `--plot-only` (choose one).

The sweep compares windows on the same sampled test years, so the best window's performance is exploratory rather than an independent final evaluation.

## Data Sources
- **Fire occurrence (`ca_fire_data.csv`):** California records from the Fire Program Analysis Fire-Occurrence Database (FPA FOD). FPA FOD reference: Short, Karen C. 2026. *Spatial wildfire occurrence data for the United States, 1992-2024 [FPA_FOD_20260615].* 7th Edition. Fort Collins, CO: Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2013-0009.7
    - Filter to California and export the required attributes and WGS84 point geometry as WKT.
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
