# Large-Fire-Natural-Built
Predicting Large Fire Risk Using the Natural and Built Environment

# Dependencies used
pip install pandas numpy scikit-learn geopandas shapely pyproj torch torchvision torchaudio matplotlib seaborn

# Data Sources
- ca_fire_data.csv: All fire events in California, 1992-2020.
   -  Source: Short, Karen C. 2022. Spatial wildfire occurrence data for the United States, 1992-2020 [FPA_FOD_20221014]. 6th Edition. Fort Collins, CO: Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2013-0009.6
- GridMet: Daily high-spatial resolution (~4-km, 1/24th degree) surface meteorological data covering the contiguous US.
    - Variables: pr, sph, bi, energy release component (erc), 100‑hour and 1000‑hour dead fuel moisture (fm100, fm1000), potential evapotranspiration (pet), maximum and minimum relative humidity (rmax, rmin), maximum and minimum temperature (tmmx, tmmn), wind speed (vs), and vapor pressure deficit (vpd)
- Roads:
    - Arizona All Road Network: https://azgeo-open-data-agic.hub.arcgis.com/datasets/azgeo::adot-2024-highway-performance-monitoring-system-hpms-roadway-data/about?layer=6
    - California All Public Roads: https://gisdata-caltrans.opendata.arcgis.com/datasets/2d56e65de89c418780056651640291e8_0/about
    - Nevada Statewide: https://geohub-ndot.hub.arcgis.com/datasets/NDOT::ownershipmaintenance-1/about
    - Nevada Highway System: https://geohub-ndot.hub.arcgis.com/datasets/NDOT::nhs-2/about
    - Oregon All Public Roads: https://geohub.oregon.gov/datasets/oregon-geo::all-public-roads/about
    - BLM Roads: https://gbp-blm-egis.hub.arcgis.com/datasets/BLM-EGIS::blm-natl-gtlf-limited-public-motorized-roads/about
    - National Forest System: https://data-usfs.hub.arcgis.com/datasets/usfs::national-forest-system-roads-feature-layer/about
- Population: Global Human Settlement (GHS) Population Grid. Resolutions: 100 m and 1 km. Epochs: All 1990-2020. Tiles: R4_C8, R4_C9, R5_C8, R5_C9, R6_C8

# Methodology


