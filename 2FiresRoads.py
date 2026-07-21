import os
import numpy as np
import pandas as pd
import geopandas as gpd
os.chdir("GridMetData")

#### Load fires output ####
fires_csv = pd.read_csv('fires_with_weather.csv')
fires_csv['geometry'] = gpd.GeoSeries.from_wkt(fires_csv['geometry']) #Convert wkt (point) to geospatial
fires = gpd.GeoDataFrame(fires_csv, geometry='geometry', crs='EPSG:4326')
counties = gpd.read_file("Shapefiles/cb_2018_us_county_500k/cb_2018_us_county_500k.shp")
selected_states = ["04", "06", "32", "41"]

#### Population Density and Roads ####
blm_roads = gpd.read_file("Shapefiles/Roads/BLM_Public_Trails/BLM_Natl_GTLF_Limited_Public_Motorized_Trails.shp") #study states + WA
usfs_roads = gpd.read_file("Shapefiles/Roads/National_Forest_System_Roads/National_Forest_System_Roads.shp") #all of US
#ca_highways = gpd.read_file("Shapefiles/Roads/Ca_SHN_Lines/SHN_Lines.shp")  #Original highways (may be replaced)
ca_public = gpd.read_file("Shapefiles/Roads/Ca_All_Roads/All_Roads.shp")
or_highways = gpd.read_file("Shapefiles/Roads/Oregon_Highways/Oregon_Highway_Network.shp")
or_public = gpd.read_file("Shapefiles/Roads/Oregon_All_Public_Roads/All_Public_Roads.shp")
az_roads = gpd.read_file("Shapefiles/Roads/Arizona_All_Roads/AllRoadsNetwork_2024.shp") #all roads network
nv_highways = gpd.read_file("Shapefiles/Roads/Nevada_Highways/NHS.shp")
nv_public = gpd.read_file("Shapefiles/Roads/Nevada_All_Public_Roads/OwnershipMaintenance.shp")

#Reproject to 5070 because distance is measured in meters
target_crs = "EPSG:5070"
#ca_highways = ca_highways.to_crs(target_crs)[['geometry']]   # keep original but will not be used below
ca_public = ca_public.to_crs(target_crs)  #Keep all columns for filtering, then extract geometry later
or_highways = or_highways.to_crs(target_crs)[['geometry']]
or_public = or_public.to_crs(target_crs)[['geometry']]
az_roads = az_roads.to_crs(target_crs)
nv_highways = nv_highways.to_crs(target_crs)[['geometry']]
nv_public = nv_public.to_crs(target_crs)[['geometry']]
usfs_roads = usfs_roads.to_crs(target_crs)[['geometry']]
blm_roads = blm_roads.to_crs(target_crs)[['geometry']]

# Extract California state highways using RouteId (avoids duplicate representation)
ca_highway_mask = ca_public['RouteId'].str.startswith(('I', 'US', 'SR', 'SHS', 'SHA'))
ca_highways_from_public = ca_public[ca_highway_mask][['geometry']].copy()
ca_public = ca_public[~ca_highway_mask][['geometry']].copy()
print(f"CA highways from All_Roads: {len(ca_highways_from_public)} segments")
print(f"CA local public roads: {len(ca_public)} segments")

# Split Arizona roads into highways vs. local public using RouteNameS prefixes
az_highway_mask = az_roads['RouteNameS'].fillna('').astype(str).str.startswith(('I-', 'US', 'AZ', 'SR'))
az_highways = az_roads[az_highway_mask][['geometry']].copy()
az_public = az_roads[~az_highway_mask][['geometry']].copy()

# Combine all highways (CA (from All_Roads), OR, NV, AZ)
all_highways = gpd.GeoDataFrame(pd.concat([ca_highways_from_public, or_highways, nv_highways, az_highways], ignore_index=True),
    geometry='geometry', crs=target_crs)
all_public = gpd.GeoDataFrame(pd.concat([ca_public, or_public, nv_public, az_public], ignore_index=True),
    geometry='geometry', crs=target_crs)

study_states = counties[counties['STATEFP'].isin(selected_states)].to_crs(target_crs)
study_states_union = study_states.union_all() #combine all 4 state polygons into one shape ##use union_all or unary_union
usfs_roads = gpd.clip(usfs_roads, study_states_union) #geodataframe, mask
fires_roads = fires.copy().to_crs(target_crs)

##Public Roads (local public)
fires_roads = fires_roads.drop(columns=[c for c in fires_roads.columns if 'index_right' in c])
fires_roads = gpd.sjoin_nearest(fires_roads, all_public, how='left', distance_col='dist_public_road_m')
fires_roads = fires_roads[~fires_roads.index.duplicated(keep='first')]
fires_roads = fires_roads.drop(columns=[c for c in fires_roads.columns if 'index_right' in c])
print(fires_roads.columns)
print(fires_roads["dist_public_road_m"].head(10))

##Highways (state maintained)
fires_roads = gpd.sjoin_nearest(fires_roads, all_highways, how='left', distance_col='dist_highway_m')
fires_roads = fires_roads[~fires_roads.index.duplicated(keep='first')]
fires_roads = fires_roads.drop(columns=[c for c in fires_roads.columns if 'index_right' in c])
print(fires_roads["dist_highway_m"].head(10))

##USFS Roads
fires_roads = gpd.sjoin_nearest(fires_roads, usfs_roads, how='left', distance_col='dist_usfs_road_m')
fires_roads = fires_roads[~fires_roads.index.duplicated(keep='first')]
fires_roads = fires_roads.drop(columns=[c for c in fires_roads.columns if 'index_right' in c])
print(fires_roads["dist_usfs_road_m"].head(10))

#BLM Roads
fires_roads = gpd.sjoin_nearest(fires_roads, blm_roads, how='left', distance_col='dist_blm_road_m')
fires_roads = fires_roads[~fires_roads.index.duplicated(keep='first')]
fires_roads = fires_roads.drop(columns=[c for c in fires_roads.columns if 'index_right' in c])
print(fires_roads["dist_blm_road_m"].head(10))

##Convert to km
fires_roads['dist_public_road_km'] = fires_roads['dist_public_road_m'] / 1000
fires_roads['dist_highway_km'] = fires_roads['dist_highway_m'] / 1000
fires_roads['dist_usfs_road_km'] = fires_roads['dist_usfs_road_m'] / 1000
fires_roads['dist_blm_road_km'] = fires_roads['dist_blm_road_m'] / 1000
fires_roads = fires_roads.drop(columns=['dist_public_road_m', 'dist_highway_m', 'dist_usfs_road_m', 'dist_blm_road_m'])

##Save
fires_roads = fires_roads.to_crs("EPSG:4326")
fires_roads.to_csv('fires_with_weather_roads.csv', index=False)
print(fires_roads[['FIRE_NAME', 'FIRE_SIZE', 'dist_public_road_km', 'dist_highway_km', 'dist_usfs_road_km', 'dist_blm_road_km']].head(10))