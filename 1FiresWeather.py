import os
import pandas as pd
import geopandas as gpd
from shapely import wkt
from datetime import timedelta

os.chdir("GridMetData") #Change path!
counties = gpd.read_file("Shapefiles/cb_2018_us_county_500k/cb_2018_us_county_500k.shp")
fires_csv = pd.read_csv("ca_fire_data.csv")

# 1 - Counties to Fire
### keep NA vals with coordinates since they can still be pinpointed
fires_csv['geometry'] = fires_csv['geometry'].apply(wkt.loads) #wkt loads changes it back to geometric
fires = gpd.GeoDataFrame(fires_csv, geometry='geometry', crs='EPSG:4326')

fires = fires.to_crs(epsg = 4326)
counties = counties.to_crs(epsg = 4326)
fires_counties_joined = gpd.sjoin(fires, counties, how="left", predicate="within")

print(fires_counties_joined.shape)
print(fires_counties_joined.columns.tolist())
 
###How many fires didn't match a county:
print(fires_counties_joined['GEOID'].isna().sum())

#2 - GEOID and Weather
weather_dir = "/proj/zefflab/projects/FireData/GridMetData/WeatherData"
selected_states = ["04", "06", "32", "41"] #Arizona, California, Nevada, Oregon
#Select only folders from selected states:
selected_weather = [
    f for f in os.listdir(weather_dir)
    if os.path.isdir(os.path.join(weather_dir, f))
    and f.split('_')[0] in selected_states
]

###Get FIPS from folder names:
folder_to_geoid = {}
for folder in os.listdir(weather_dir):
    if not os.path.isdir(os.path.join(weather_dir, folder)): #
        continue
    state_fips, county_name = folder.split('_', 1) #06_Fresno to 06, Fresno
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
    fires_counties_joined[var] = None   #empty columns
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
        val_prev = 0
        for prev_day in range(1, 8):
          lag_date = fire_date - timedelta(prev_day) #calculate lag date
          val_prev += float(var_data.loc[lag_date].iloc[0])
        val = var_data.loc[fire_date].iloc[0]
        fires_counties_joined.at[idx, var] = val #write fire day value
        fires_counties_joined.at[idx, var + "_week_prior"] = val_prev #write 7 day sum
fires_counties_joined.to_csv('fires_with_weather.csv', index=False)