###Exact WUI grid features and historical daily BiLSTM scores
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from scipy.ndimage import distance_transform_cdt
from shapely.geometry import box
import torch
from importlib import import_module
#Reuse model functions and the exact training feature order without retraining.
training = import_module('5BILSTMAttention')
from matplotlib import use
use('Agg')
import matplotlib.pyplot as plt
DEFAULT_ROOT, COUNTY_FILE = training.DEFAULT_ROOT, training.COUNTY_FILE
weather_vars, static_features = training.weather_vars, training.static_features
before_days, after_days = training.before_days, training.after_days
paths, read_weather = training.paths, training.read_weather
weather_sequences, usable_weather = training.weather_sequences, training.usable_weather
scale_seq, scale_static = training.scale_seq, training.scale_static
load_model, calibrate = training.load_model, training.calibrate

#Editable, approximate study rectangles (west, south, east, north), clipped to the named county.
#These are study areas, not official WUI boundaries or wildfire perimeters.
AREAS = {'Santa_Monica_Mountains': ('06037', [-118.85, 34.00, -118.38, 34.17]),
         'Altadena_Foothills': ('06037', [-118.24, 34.14, -117.92, 34.30]),
         'Berkeley_Oakland_Hills': ('06001', [-122.32, 37.76, -122.10, 37.96])}
#Use the same seven population epochs and thresholds as the fire preprocessing script.
GHS_EPOCHS = [1990, 1995, 2000, 2005, 2010, 2015, 2020]
THRESHOLDS = {'urban': 1500, 'suburban': 300, 'low_density': 50, 'rural': 10}
MAX_K = 800
TARGET_CRS = 'EPSG:5070'


###STUDY AREAS AND GRID CENTERS

#Select the population raster nearest to the year being evaluated.
def closest_epoch(year):
    return min(GHS_EPOCHS, key=lambda epoch: abs(epoch-year))


def make_areas(root, config):
    #Study rectangles are longitude/latitude bounds; clip them to their named county first.
    counties = gpd.read_file(root / COUNTY_FILE).to_crs('EPSG:4326')
    counties['GEOID'] = counties['GEOID'].astype(str).str.zfill(5)
    rows = []
    for name, (geoid, bounds) in config.items():
        county = counties[counties.GEOID == geoid]
        if county.empty:
            raise ValueError(f'County not found: {geoid}')
        #Restrict the rectangle to the county so every grid center has the correct county weather.
        geom = county.geometry.union_all().intersection(box(*bounds))
        if geom.is_empty:
            raise ValueError(f'Empty study area: {name}')
        rows.append(dict(area=name, GEOID=geoid, geometry=geom))
    return gpd.GeoDataFrame(rows, crs='EPSG:4326')


def make_grid(areas, grid_km):
    rows = []
    #EPSG:5070 coordinates are meters; convert grid spacing from kilometers.
    step = grid_km * 1000
    for _, row in areas.to_crs(TARGET_CRS).iterrows():
        x0,y0,x1,y1 = row.geometry.bounds
        #Place regular grid centers half a cell from the bounding box edges.
        xx, yy = np.meshgrid(np.arange(x0+step/2,x1,step), np.arange(y0+step/2,y1,step))
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xx.ravel(),yy.ravel()),crs=TARGET_CRS)
        #Discard centers outside the clipped study polygon.
        pts = pts[pts.geometry.within(row.geometry)].copy()
        if pts.empty:
            raise ValueError(f'No grid points in {row.area}; reduce grid spacing.')
        pts['area'], pts['GEOID'] = row.area,row.GEOID
        #Stable identifiers allow road features and population epochs to be matched across dates.
        pts['grid_id'] = [f'{row.area}_{i:05}' for i in range(len(pts))]
        rows.append(pts)
    return gpd.GeoDataFrame(pd.concat(rows,ignore_index=True),crs=TARGET_CRS)


###ROAD FEATURES: same sources, projection and highway definitions as 1FiresWeatherRoads.py

def road_features(root, grid):
    road_dir = root / 'Shapefiles/Roads'
    #Load and project each road network into the same metric CRS as the grid.
    def read(name):
        print(f'Loading road layer {name}', flush=True)
        return gpd.read_file(road_dir / name).to_crs(TARGET_CRS)
    #Combine the relevant road layers and find the nearest geometry to each grid center.
    def distance(layers, col):
        roads = gpd.GeoDataFrame(pd.concat([x[['geometry']] for x in layers],ignore_index=True),crs=TARGET_CRS)
        roads = roads[roads.geometry.notna() & ~roads.geometry.is_empty]
        if roads.empty:
            raise ValueError(f'No roads for {col}')
        joined = gpd.sjoin_nearest(grid[['grid_id','geometry']],roads,how='left',distance_col='meters')
        #Multiple equidistant roads can match; keep the minimum and convert meters to kilometers.
        grid[col] = grid.grid_id.map(joined.groupby('grid_id').meters.min()) / 1000
    ca = read('Ca_All_Roads/All_Roads.shp')
    az = read('Arizona_All_Roads/AllRoadsNetwork_2024.shp')
    #Separate highways from other public roads using the original route prefixes.
    ca_high = ca.RouteId.fillna('').astype(str).str.startswith(('I','US','SR','SHS','SHA'))
    az_high = az.RouteNameS.fillna('').astype(str).str.startswith(('I-','US','AZ','SR'))
    distance([ca[ca_high],az[az_high],read('Oregon_Highways/Oregon_Highway_Network.shp'),
              read('Nevada_Highways/NHS.shp')],'dist_highway_km')
    distance([ca[~ca_high],az[~az_high],read('Oregon_All_Public_Roads/All_Public_Roads.shp'),
              read('Nevada_All_Public_Roads/OwnershipMaintenance.shp')],'dist_public_road_km')
    del ca,az
    usfs = read('National_Forest_System_Roads/National_Forest_System_Roads.shp')
    counties = gpd.read_file(root / COUNTY_FILE).to_crs(TARGET_CRS)
    #Restrict national forest roads to the four states used by the fire preprocessing code.
    mask = counties[counties.STATEFP.astype(str).str.zfill(2).isin(['04','06','32','41'])].geometry.union_all()
    distance([gpd.clip(usfs,mask)],'dist_usfs_road_km')
    del usfs
    distance([read('BLM_Public_Trails/BLM_Natl_GTLF_Limited_Public_Motorized_Trails.shp')],'dist_blm_road_km')
    return grid


###GHS FEATURES: replicate the original first qualifying square search, without scanning every smaller square

def population_features(root, grid, epoch):
    result = grid.copy()
    #Process both GHS resolutions independently; the model expects distance features at both scales.
    for res,suffix in [(100,'100m'),(1000,'1km')]:
        path = root / 'GHS_Mosaics' / f'GHS_POP_{epoch}_{res}m_mosaic.tif'
        if not path.exists():
            raise FileNotFoundError(f'{path}; generate mosaics with 2FiresPop.py first.')
        result[f'pop_density_{suffix}'] = np.nan
        for label in THRESHOLDS:
            result[f'dist_{label}_km_{suffix}'] = np.nan
        with rasterio.open(path) as src:
            cell_m = src.res[0]
            if not np.isclose(cell_m,res) or not np.isclose(src.res[1],res):
                raise ValueError(f'Unexpected raster resolution {src.res}: {path}')
            #Transform point coordinates into the mosaic CRS before converting to row and column numbers.
            pts = grid.to_crs(src.crs)
            for area, sub in pts.groupby('area'):
                #Crop to the study area's cells plus the exact original 799-cell search limit.
                rc = np.array([src.index(p.x,p.y) for p in sub.geometry])
                #Ignore centers outside the raster extent; keep their features missing.
                valid = (rc[:,0]>=0)&(rc[:,0]<src.height)&(rc[:,1]>=0)&(rc[:,1]<src.width)
                if not valid.any():
                    continue
                rc, ids = rc[valid], sub.index[valid]
                pad = MAX_K-1
                r0,c0 = np.maximum(rc.min(axis=0)-pad,0)
                r1,c1 = np.minimum(rc.max(axis=0)+pad+1,[src.height,src.width])
                window = Window(int(c0),int(r0),int(c1-c0),int(r1-r0))
                data = src.read(1,window=window,masked=True).astype(np.float32).filled(0)
                data = np.nan_to_num(np.maximum(data,0),nan=0)
                #Raster values are population counts; divide by cell area in square kilometers.
                density = data / (cell_m/1000)**2
                #Convert full-raster indices into the cropped window's local row and column indices.
                rc -= [r0,c0]
                result.loc[ids,f'pop_density_{suffix}'] = density[rc[:,0],rc[:,1]]
                #Search independently for cells above each of the four settlement-density thresholds.
                for label,threshold in THRESHOLDS.items():
                    above = density > threshold #Original strict > threshold
                    if not above.any():
                        continue
                    #Chebyshev distance identifies the first square that contains a qualifying cell.
                    #Compute the first successful square radius for all cells at once, rather than looping over 799 squares per point.
                    steps = distance_transform_cdt(~above,metric='chessboard')
                    values = []
                    for r,c in rc:
                        k = max(1,int(steps[r,c])) #Original starts at ring k=1, includes center
                        if k >= MAX_K:
                            values.append(np.nan)
                            continue
                        a,b = max(0,r-k),min(above.shape[0],r+k+1)
                        x,y = max(0,c-k),min(above.shape[1],c+k+1)
                        #Within that first successful square, find the nearest qualifying cell by Euclidean cell distance.
                        rr,cc = np.where(above[a:b,x:y])
                        values.append(np.sqrt((rr+a-r)**2+(cc+x-c)**2).min()*cell_m/1000)
                    result.loc[ids,f'dist_{label}_km_{suffix}'] = values
                print(f'GHS {epoch} {res}m {area}: {len(ids)} grid points',flush=True)
    return result


###BUILD AND SAVE REUSABLE STATIC FEATURES

def build_grid(root,out,areas,grid_km,epochs):
    #Calculate time-independent road distances once, then attach population features for each required epoch.
    grid = road_features(root,make_grid(areas,grid_km))
    rows = []
    for epoch in epochs:
        sub = population_features(root,grid,epoch).to_crs('EPSG:4326')
        sub['longitude'],sub['latitude'] = sub.geometry.x,sub.geometry.y
        sub['epoch'] = epoch
        rows.append(pd.DataFrame(sub.drop(columns='geometry')))
    grid = pd.concat(rows,ignore_index=True)
    #Check all model features for each grid center and population epoch.
    grid['valid'] = np.isfinite(grid[static_features]).all(axis=1)
    #Use exactly the same grid centers in all epochs; otherwise temporal shifts could be coverage artifacts.
    complete = grid.groupby('grid_id').valid.all()
    grid['common_grid'] = grid.grid_id.map(complete)
    #Report how many original grid centers can be used consistently throughout the requested time period.
    coverage = grid.groupby(['area','epoch']).agg(n_grid=('grid_id','size'),n_valid=('valid','sum'),n_common=('common_grid','sum')).reset_index()
    coverage.to_csv(out/'grid_coverage.csv',index=False)
    print(coverage.to_string(index=False),flush=True)
    if (coverage.n_common/coverage.n_grid < .80).any():
        raise ValueError('Less than 80% of grid centers usable across epochs. Check grid_coverage.csv.')
    grid.to_csv(out/'grid_static_features.csv.gz',index=False,compression='gzip')
    return grid


###DAILY SCORE: county weather embedding calculated once per date, then combined with every grid cell
@torch.no_grad()
def score_grid(model,c,X_seq,X_static,include_cells=False):
    #Inference is factorized exactly as the trained model: same county weather per grid center.
    #Compute one county weather embedding per day, rather than repeating the BiLSTM for every grid center.
    hidden,_,_ = model.weather_embedding(torch.from_numpy(X_seq))
    x_static = torch.from_numpy(X_static)
    n_days,n_cells = len(X_seq),len(X_static)
    raw_mean,cal_mean,raw_p95,raw_max,cell_values = [],[],[],[],[]
    #Only classify 32 days at a time to limit the size of the expanded weather/static tensors.
    for start in range(0,n_days,32):
        h = hidden[start:start+32]
        n = len(h)
        #Repeat each day's weather embedding across grid centers and each static vector across days.
        weather_batch = h[:, None, :].expand(-1, n_cells, -1).reshape(n*n_cells, -1)
        static_batch = x_static[None, :, :].expand(n, -1, -1).reshape(n*n_cells, -1)
        logits = model.classify(weather_batch, static_batch)
        p = torch.sigmoid(logits).numpy().reshape(n, n_cells)
        raw_mean.extend(p.mean(axis=1))
        raw_p95.extend(np.quantile(p,.95,axis=1))
        raw_max.extend(p.max(axis=1))
        #Average calibrated conditional scores separately; neither this nor the raw mean is an area-day event probability.
        cal_mean.extend(calibrate(p,c['coef'],c['intercept']).mean(axis=1))
        if include_cells:
            cell_values.append(p)
    summary = dict(mean_score=raw_mean, mean_conditional_calibrated_score=cal_mean,p95_cell_score=raw_p95,max_cell_score=raw_max)
    return summary, np.concatenate(cell_values) if include_cells else None


###DRY-SEASON COUNTERFACTUAL

def extend_dryness(df_w, years, days):
    #Stress test: assumed end of dry season Oct 1; carry observed earlier-season non-wind weather forward.
    #Preserve actual wind. This mixed weather is hypothetical, not a meteorological forecast.
    shifted = df_w.copy()
    #Carry earlier-season non-wind weather into autumn, including humidity and fuel moisture; preserve wind.
    cols = [v for v in weather_vars if v != 'vs']
    for year in years:
        start = pd.Timestamp(year,10,1)
        dates = df_w.index.intersection(pd.date_range(start,periods=days))
        #For each target day use weather from exactly the specified number of days earlier.
        donor = dates - pd.Timedelta(days=days)
        shifted.loc[dates,cols] = df_w.reindex(donor)[cols].to_numpy()
    return shifted


###LOCAL WIND AND VPD RESPONSE
#The first ten days and all static variables stay fixed. Only wind and VPD in the last
#four days change. Constant values are sensitivity tests, not physical weather forecasts.
def weather_tests(root,out,grid,areas,checkpoint,dates):
    #Restore the saved model and its exact training-time scaling and calibration.
    model,c = load_model(checkpoint)
    cols = [weather_vars.index(var) for var in c['weather_vars']]
    if not {'vs','vpd'}.issubset(c['weather_vars']):
        raise ValueError('Wind and VPD must both be included in the checkpoint.')
    grid = grid[grid.common_grid.astype(bool)]
    geoid_weather = read_weather(root)
    levels = [10,25,50,75,90,95,99]
    rows = []
    for _,area in areas.iterrows():
        df_w = geoid_weather[area.GEOID]
        #Use four-day means of all historical calendar days, not only recorded fire dates.
        #Choose reference percentiles from historical four-day means before 2015 only.
        ref = df_w.loc[:'2014-12-31',['vs','vpd']].rolling(4,min_periods=4).mean().dropna()
        if ref.empty:
            raise ValueError(f'No training-period reference weather for {area.area}')
        wind_vals = np.percentile(ref.vs,levels)
        vpd_vals = np.percentile(ref.vpd,levels)
        for date in dates:
            date = pd.Timestamp(date)
            #Use the area's fixed grid centers with population features for the selected date's epoch.
            cells = grid[(grid.area==area.area)&(grid.epoch==closest_epoch(date.year))]
            if cells.empty:
                raise ValueError(f'Missing grid for {area.area} in {date.year}')
            X_seq = weather_sequences(df_w,[date])
            if not usable_weather(X_seq)[0]:
                print(f'Skipping scenario {area.area} {date.date()}: incomplete weather',flush=True)
                continue
            X_static = scale_static(cells[static_features].to_numpy(),np.array(c['static_mean']),np.array(c['static_scale']))
            def evaluate(raw):
                scaled = scale_seq(raw[:,:,cols],np.array(c['median']),np.array(c['seq_mean']),np.array(c['seq_scale']))
                scores,_ = score_grid(model,c,scaled,X_static)
                return {k: float(v[0]) for k,v in scores.items()}
            #Compute the observed-weather reference before making counterfactual changes.
            base = evaluate(X_seq)
            for wp,w in zip(levels,wind_vals):
                for dp,d in zip(levels,vpd_vals):
                    #Copy the full sequence so the ten pre-ignition days and other variables are identical for every scenario.
                    seq = X_seq.copy()
                    seq[:,before_days:,weather_vars.index('vs')] = w
                    seq[:,before_days:,weather_vars.index('vpd')] = d
                    score = evaluate(seq)
                    rows.append(dict(area=area.area,date=date,wind_percentile=wp,vpd_percentile=dp,wind_ms=w,vpd_kpa=d,
                                     observed_mean_score=base['mean_score'],mean_score_change=score['mean_score']-base['mean_score'],**score))
    if not rows:
        print('No complete scenario dates; no wind/VPD experiment saved.',flush=True)
        return
    table = pd.DataFrame(rows)
    table.to_csv(out/'wind_vpd_grid.csv',index=False)
    for (area,date),sub in table.groupby(['area','date']):
        matrix = sub.pivot(index='vpd_percentile',columns='wind_percentile',values='mean_score')
        fig,ax = plt.subplots(figsize=(7,5),layout='constrained')
        im = ax.imshow(matrix,origin='lower',aspect='auto',cmap='magma',vmin=0,vmax=1)
        ax.set_xticks(range(len(levels)),levels)
        ax.set_yticks(range(len(levels)),levels)
        ax.set(xlabel='Wind percentile',ylabel='VPD percentile',title=f'{area.replace("_"," ")} | {date:%Y-%m-%d} sensitivity')
        fig.colorbar(im,ax=ax,label='Mean raw conditional large-fire score')
        fig.savefig(out/f'{area}_{date:%Y%m%d}_wind_vpd.png',dpi=200)
        plt.close(fig)
    print('Saved paired wind/VPD sensitivity tests.',flush=True)


###HISTORICAL DAILY SCORING

def run_scores(root,out,grid,areas,start_year,end_year,checkpoint,dry_season,map_dates):
    (out/'daily_score_manifest.json').unlink(missing_ok=True)
    #Restore the saved model and its exact training-time scaling and calibration.
    model,c = load_model(checkpoint)
    if c['static_features'] != static_features:
        raise ValueError('Static feature order incompatible with grid features.')
    cols = [weather_vars.index(var) for var in c['weather_vars']]
    geoid_weather = read_weather(root)
    grid = grid[grid.common_grid.astype(bool)].copy()
    #Remove optional outputs from an earlier run so later analysis cannot mix configurations.
    for filename in ['dryseason_daily_scores.csv.gz', 'selected_grid_day_scores.csv.gz', 'wind_vpd_grid.csv']:
        (out/filename).unlink(missing_ok=True)
    #Include every calendar day, even when there was no recorded fire or weather is unavailable.
    dates = pd.date_range(f'{start_year}-01-01',f'{end_year}-12-31')
    observed_rows,scenario_rows,map_rows = [],[],[]
    for _,area in areas.iterrows():
        if area.GEOID not in geoid_weather:
            raise ValueError(f'No daily weather for {area.area}')
        df_w = geoid_weather[area.GEOID]
        data = grid[grid.area == area.area]
        #Zero extension is the original weather; counterfactuals are stored separately.
        scenarios = {0:df_w}
        if dry_season:
            scenarios.update({d:extend_dryness(df_w,range(2018,2021),d) for d in [30,60,90]})
        for year in range(start_year,end_year+1):
            sub_dates = dates[dates.year==year]
            epoch = closest_epoch(year)
            #Select the same grid centers for every date in the year, with that year's closest GHS epoch.
            cells = data[data.epoch==epoch].sort_values('grid_id')
            if cells.empty:
                raise ValueError(f'Missing grid epoch {epoch}')
            X_static = scale_static(cells[static_features].to_numpy(),np.array(c['static_mean']),np.array(c['static_scale']))
            for extension,weather in scenarios.items():
                if extension and year not in range(2018,2021):
                    continue
                #Build a weather sequence for every hypothetical ignition date in this year.
                X_seq = weather_sequences(weather,sub_dates)
                future = X_seq[:,before_days:,:]
                #Wind and VPD must be observed on all four days for the joint-weather plots.
                weather_pair_valid = np.isfinite(future[:,:,[weather_vars.index('vs'),weather_vars.index('vpd')]]).all(axis=(1,2))
                #Apply the training weather-coverage rule; require complete four-day wind and VPD as well.
                valid = usable_weather(X_seq)&weather_pair_valid
                date_table = pd.DataFrame(dict(area=area.area,GEOID=area.GEOID,date=sub_dates,extension_days=extension,
                                               valid_weather=valid,n_grid=len(cells),epoch=epoch,
                                               missing_input_fraction=(~np.isfinite(X_seq[:,:,cols])).mean(axis=(1,2)),
                                               fm100_missing_days=(~np.isfinite(X_seq[:,:,weather_vars.index('fm100')])).sum(axis=1)))
                for col in ['mean_score','mean_conditional_calibrated_score','p95_cell_score','max_cell_score','wind_4day','vpd_4day']:
                    date_table[col]=np.nan
                date_table.loc[weather_pair_valid,'wind_4day']=future[weather_pair_valid,:,weather_vars.index('vs')].mean(axis=1)
                date_table.loc[weather_pair_valid,'vpd_4day']=future[weather_pair_valid,:,weather_vars.index('vpd')].mean(axis=1)
                #Only score dates with usable observations; missing days remain in the output with NaN scores.
                if valid.any():
                    #Use the checkpoint's weather medians and scalers rather than fitting to the study dates.
                    X_valid = scale_seq(X_seq[valid][:,:,cols],np.array(c['median']),np.array(c['seq_mean']),np.array(c['seq_scale']))
                    scores,_ = score_grid(model,c,X_valid,X_static)
                    for col,values in scores.items():
                        date_table.loc[valid,col]=values
                    #Save individual cell scores only for requested observed-weather map dates to limit disk use.
                    if extension==0 and len(map_dates):
                        take = sub_dates[valid].isin(map_dates)
                        if take.any():
                            _,cell_scores=score_grid(model,c,X_valid[take],X_static,True)
                            for date,p in zip(sub_dates[valid][take],cell_scores):
                                table=cells[['area','grid_id','longitude','latitude']].copy()
                                table['date']=date
                                table['raw_score']=p
                                map_rows.append(table)
                #Keep the original daily time series separate from dry-season counterfactual rows.
                if extension==0:
                    observed_rows.append(date_table)
                if dry_season and year in range(2018,2021):
                    scenario_rows.append(date_table)
            print(f'{area.area} {year} complete',flush=True)
    pd.concat(observed_rows,ignore_index=True).to_csv(out/'daily_area_scores.csv.gz',index=False,compression='gzip')
    if scenario_rows:
        pd.concat(scenario_rows,ignore_index=True).to_csv(out/'dryseason_daily_scores.csv.gz',index=False,compression='gzip')
    if map_rows:
        map_df = pd.concat(map_rows,ignore_index=True)
        map_df.to_csv(out/'selected_grid_day_scores.csv.gz',index=False,compression='gzip')
        for (name,date), sub in map_df.groupby(['area','date']):
            fig,ax = plt.subplots(figsize=(7,5),layout='constrained')
            areas[areas['area']==name].boundary.plot(ax=ax,color='gray',linewidth=.8)
            im = ax.scatter(sub.longitude,sub.latitude,c=sub.raw_score,cmap='magma',vmin=0,vmax=1,marker='s',s=24)
            fig.colorbar(im,ax=ax,label='Raw conditional large-fire score')
            ax.set_title(f'{name.replace("_"," ")} | {date:%Y-%m-%d}')
            ax.set(xlabel='Longitude',ylabel='Latitude')
            fig.savefig(out/f'{name}_{date:%Y%m%d}_grid.png',dpi=200)
            plt.close(fig)
    #Record checkpoint identity and run settings so results can be traced to the model that produced them.
    manifest=dict(checkpoint=str(checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  start_year=start_year,end_year=end_year,model=c['model_name'],seed=c['seed'],
                  dry_season=dry_season,weather_window=[-before_days,after_days])
    (out/'daily_score_manifest.json').write_text(json.dumps(manifest,indent=2))


###COMMAND-LINE OPTIONS

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Build WUI grid features and score daily historical weather.')
    parser.add_argument('--root',default=os.environ.get('GRIDMET_ROOT',DEFAULT_ROOT))
    parser.add_argument('--results-dir', type=Path, help='Use the same results folder as file 5')
    parser.add_argument('--grid-km',type=float,default=2)
    parser.add_argument('--start-year',type=int,default=1992)
    parser.add_argument('--end-year',type=int,default=2025)
    parser.add_argument('--areas-json',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--reuse-grid',action='store_true')
    parser.add_argument('--grid-only',action='store_true')
    parser.add_argument('--dry-season',action='store_true')
    parser.add_argument('--map-dates',nargs='*',default=[])
    parser.add_argument('--scenario-dates',nargs='+',default=[],help='Optional wind/VPD sensitivity dates (YYYY-MM-DD)')
    args=parser.parse_args()
    if args.grid_km<=0 or args.start_year>args.end_year:
        parser.error('Invalid grid size or year range')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    root, out = paths(args.root, args.results_dir)
    #Resolve explicit paths before changing the working directory.
    areas_json = args.areas_json.expanduser().resolve() if args.areas_json else None
    checkpoint_path = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    if args.root == DEFAULT_ROOT:
        os.chdir('/hickory/proj/zefflab/projects/FireData/GridMetData/')
    else:
        os.chdir(root)
    config = json.loads(areas_json.read_text()) if areas_json else AREAS
    areas=make_areas(root,config)
    #Only load GHS epochs needed for the requested years.
    epochs=sorted({closest_epoch(y) for y in range(args.start_year,args.end_year+1)})
    grid_manifest=dict(areas=config,grid_km=args.grid_km,epochs=epochs)
    if args.reuse_grid:
        #Reject cached features if spacing, area bounds or required epochs have changed.
        if json.loads((out/'grid_manifest.json').read_text())!=json.loads(json.dumps(grid_manifest)):
            raise ValueError('Grid configuration changed; rebuild without --reuse-grid.')
        grid=pd.read_csv(out/'grid_static_features.csv.gz',dtype={'GEOID':str})
    else:
        (out/'daily_score_manifest.json').unlink(missing_ok=True)
        grid=build_grid(root,out,areas,args.grid_km,epochs)
        (out/'grid_manifest.json').write_text(json.dumps(grid_manifest,indent=2))
        areas.to_file(out/'study_areas.geojson',driver='GeoJSON')
    if not args.grid_only:
        checkpoint = checkpoint_path or (out / (out/'selected_model.txt').read_text().strip())
        run_scores(root,out,grid,areas,args.start_year,args.end_year,checkpoint,args.dry_season,pd.to_datetime(args.map_dates))
        if args.scenario_dates:
            weather_tests(root,out,grid,areas,checkpoint,pd.to_datetime(args.scenario_dates))
