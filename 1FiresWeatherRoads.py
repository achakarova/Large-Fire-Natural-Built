###JOIN FIRES TO COUNTY WEATHER AND ROAD NETWORKS
import os
import argparse
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely import wkt
from datetime import timedelta

###WEATHER
def add_weather():
    counties = gpd.read_file("Shapefiles/cb_2018_us_county_500k/cb_2018_us_county_500k.shp")
    fires_csv = pd.read_csv("ca_fire_data.csv")

    # 1 - Counties to Fire
    ### keep NA vals with coordinates since they can still be pinpointed
    fires_csv['geometry'] = fires_csv['geometry'].apply(wkt.loads) #wkt loads changes it back to geometric
    fires = gpd.GeoDataFrame(fires_csv, geometry='geometry', crs='EPSG:4326')

    fires = fires.to_crs(epsg = 4326)
    counties = counties.to_crs(epsg = 4326)
    fires_counties_joined = gpd.sjoin(fires, counties, how="left", predicate="within")
    if fires_counties_joined.index.has_duplicates:
        raise ValueError("County join returned multiple counties for a fire; inspect overlapping county polygons before continuing.")

    print(fires_counties_joined.shape)
    print(fires_counties_joined.columns.tolist())
 
    ###How many fires didn't match a county:
    print(fires_counties_joined['GEOID'].isna().sum())

    #2 - GEOID and Weather
    weather_dir = "WeatherData"
    selected_states = ["04", "06", "32", "41"] #Arizona, California, Nevada, Oregon

    ###Get FIPS from folder names:
    folder_to_geoid = {}
    for folder in os.listdir(weather_dir):
        if not os.path.isdir(os.path.join(weather_dir, folder)): #
            continue
        parts = folder.split('_', 1)
        if len(parts) != 2:
            continue
        state_fips, county_name = parts #06_Fresno to 06, Fresno
        if state_fips not in selected_states: #skip states not selected
            continue
        match = counties[(counties['STATEFP'] == state_fips) & (counties['NAME'].str.lower() == county_name.lower())]
        if len(match) > 0:
             folder_to_geoid[folder] = match.iloc[0]['GEOID']
        #print(folder_to_geoid)

    # 3 - Add the weather variables 
    weather_variables = ['pr','sph','bi','erc','fm100','fm1000','pet','rmax','rmin','tmmn','tmmx','vs','vpd'] #fm1, fm10 for 2020 not working
    geoid_weather = {}
    for folder, geoid in folder_to_geoid.items():
        for var in weather_variables:
            filepath = os.path.join(weather_dir, folder, var + '.csv')
            if not os.path.exists(filepath):
                print(f"missing: {filepath}") #absent
                continue
            df = pd.read_csv(filepath,index_col=0) #Take first column in dataset = index for df
            df.index = pd.to_datetime(df.index) #index is at datetimes. can use .loc #fire weather = df.loc nd give it the datetime to look up value
            #put [df,pr] for precip
            geoid_weather.setdefault(geoid, {})[var] = df #create empty dict for geoid if first time seeing it, then assign var
            #gave error if it isn't set default

    fires_counties_joined['DISCOVERY_DATE'] = pd.to_datetime(fires_counties_joined['DISCOVERY_DATE'])
    for var in weather_variables:
        fires_counties_joined[var] = np.nan #Empty columns
        fires_counties_joined[var + "_week_prior"] = np.nan
    for idx, row in fires_counties_joined.iterrows():
        geoid = row.get('GEOID')
        fire_date = row.get('DISCOVERY_DATE') 
        if pd.isna(geoid) or pd.isna(fire_date):
            continue #skip if no county or no date 
        if geoid not in geoid_weather:
            continue #skip county outside selected states

        for var in weather_variables:
            var_data = geoid_weather[geoid].get(var) #returns None if var missing for county
            if var_data is None:
              continue
            if fire_date not in var_data.index: #Check if this date exists
              continue
            #Require all seven earlier days; missing dates remain NaN rather than crashing or becoming zero
            lag_dates = [fire_date - timedelta(prev_day) for prev_day in range(1, 8)]
            previous = pd.to_numeric(var_data.iloc[:, 0].reindex(lag_dates), errors="coerce")
            val_prev = previous.sum(min_count=7)
            val = var_data.loc[fire_date].iloc[0]
            fires_counties_joined.at[idx, var] = val #write fire day value
            fires_counties_joined.at[idx, var + "_week_prior"] = val_prev #write 7 day sum
    fires_counties_joined.to_csv('fires_with_weather.csv', index=False)

###ROADS
def add_roads():
    #### Load fires output ####
    fires_csv = pd.read_csv('fires_with_weather.csv')
    fires_csv['geometry'] = gpd.GeoSeries.from_wkt(fires_csv['geometry']) #Convert wkt (point) to geospatial
    fires = gpd.GeoDataFrame(fires_csv, geometry='geometry', crs='EPSG:4326')
    counties = gpd.read_file("Shapefiles/cb_2018_us_county_500k/cb_2018_us_county_500k.shp")
    selected_states = ["04", "06", "32", "41"]

    ###ROAD NETWORKS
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
    ca_highway_mask = ca_public['RouteId'].fillna('').astype(str).str.startswith(('I', 'US', 'SR', 'SHS', 'SHA'))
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

###RUN ONE OR BOTH STAGES
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Join fire records with county weather and road distances.")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--weather-only', action='store_true', help='Run weather only; save fires_with_weather.csv')
    stages.add_argument('--roads-only', action='store_true', help='Read fires_with_weather.csv and calculate road distances')
    args = parser.parse_args()
    os.chdir('/hickory/proj/zefflab/projects/FireData/GridMetData/')

    if not args.roads_only:
        add_weather()
    if not args.weather_only:
        add_roads()
