import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from pyproj import Transformer
os.chdir("GridMetData")

GHS_EPOCHS = [1990, 1995, 2000, 2005, 2010, 2015, 2020]
TILES = ["R4_C8", "R4_C9", "R5_C8", "R5_C9", "R6_C8"] #tiles
GHS_DIR = "GHS_Population" #folder with downloaded .tif tiles
MOSAIC_DIR = "GHS_Mosaics" #merged mosaics folder
os.makedirs(MOSAIC_DIR, exist_ok=True)

THRESHOLDS = {'urban': 1500, 'suburban': 300, 'low_density': 50, 'rural': 10} #population density thresholds (people/km2), to change
MAX_K = 800 #how many rings to search (800 * cell_m meters max) #increase value if too many NaN in Urban 100m

#Match fire year to closest GHS epoch
def closest_epoch(year):
    closest = GHS_EPOCHS[0]
    for epoch in GHS_EPOCHS:
        if abs(epoch - year) < abs(closest - year):
            closest = epoch
    return closest

#Expands outward from fire cell (r,c) one ring at a time. Ring k=1 checks the 8 immediate neighbors
def dist_to_threshold(data, r, c, cell_sqkm, threshold, max_k):
    for k in range(1, max_k):
        r0 = max(0, r - k);  r1 = min(data.shape[0], r + k + 1)
        c0 = max(0, c - k);  c1 = min(data.shape[1], c + k + 1)

        buffer_data = data[r0:r1, c0:c1] #All cells in this ring
        buffer_data = buffer_data[~np.isnan(buffer_data)] #Remove NaN values
        if buffer_data.size == 0: #empty
            continue

        max_pop = buffer_data.max() #Highest pop count in ring

        if max_pop / cell_sqkm > threshold: #Any cell above threshold
            above_rows, above_cols = np.where(data[r0:r1, c0:c1] / cell_sqkm > threshold) #find exact positions of all above threshold cells in this ring
            above_rows = above_rows + r0 #Convert from ring coords back to full array coords
            above_cols = above_cols + c0

            dists = np.sqrt((above_rows - r) ** 2 + (above_cols - c) ** 2) #Euclidean distance from fire cell to each above-threshold cell
            return float(dists.min())
    return None

fires_roads = pd.read_csv('fires_with_weather_roads.csv', low_memory=False)
fires_roads['geometry'] = gpd.GeoSeries.from_wkt(fires_roads['geometry']) #wkt string -> geometry
fires_roads = gpd.GeoDataFrame(fires_roads, geometry='geometry', crs='EPSG:4326')
fires_roads['DISCOVERY_DATE'] = pd.to_datetime(fires_roads['DISCOVERY_DATE'])
fires_roads['ghs_epoch'] = fires_roads['DISCOVERY_DATE'].dt.year.apply(closest_epoch) #Assign epoch per fire

#Merge tiles into mosaics
mosaic_files = {} #(epoch, res) -> path to merged .tif file
for epoch in GHS_EPOCHS:
    for res in [100, 1000]:
        mosaic_path = os.path.join(MOSAIC_DIR, f"GHS_POP_{epoch}_{res}m_mosaic.tif")

        if os.path.exists(mosaic_path):
            mosaic_files[(epoch, res)] = mosaic_path #Already merged, skip
            print(f"Found existing mosaic: {epoch} {res}m")
            continue

        #Find all tile files for this epoch + resolution
        paths = [
            os.path.join(GHS_DIR, f"GHS_POP_E{epoch}_GLOBE_R2023A_54009_{res}_V1_0_{tile}.tif")
            for tile in TILES
        ]
        paths = [p for p in paths if os.path.exists(p)] #Keep only files that exist

        if not paths:
            print(f"No tiles found for {epoch} {res}m — skipping")
            continue

        print(f"Merging {epoch} {res}m ({len(paths)} tiles)...")
        srcs = [rasterio.open(p) for p in paths] #Open all tiles
        mosaic, transform = merge(srcs) #One array
        meta = srcs[0].meta.copy()
        meta.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": transform
        })
        with rasterio.open(mosaic_path, "w", **meta) as dst: #Keep this for opening mosaics...
            dst.write(mosaic) #Save merged, close all tile files
        for s in srcs: s.close()
        mosaic_files[(epoch, res)] = mosaic_path
        print(f"  Saved: {mosaic_path}")

#Empty output columns
for suffix in ['100m', '1km']:
    fires_roads[f'pop_density_{suffix}'] = np.nan
    for label in THRESHOLDS:
        fires_roads[f'dist_{label}_km_{suffix}'] = np.nan

to_mollweide = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)

for (epoch, res), mosaic_path in mosaic_files.items():
    suffix = '100m' if res == 100 else '1km'
    print(f"  Processing {epoch} {res}m...")

    with rasterio.open(mosaic_path) as src:
        data = src.read(1).astype(float) #read band 1 as float array
        nodata = src.nodata
        transform = src.transform #Converts row/col <> coords
        cell_m = src.res[0]

    if nodata is not None:
        data[data == nodata] = 0 #Replace nodata with 0 (unpopulated)
    data = np.clip(data, 0, None) #Remove any negative values

    cell_sqkm = (cell_m / 1000) ** 2
    fires_subset = fires_roads[fires_roads['ghs_epoch'] == epoch]

    for idx, row in fires_subset.iterrows():
        if idx % 10000 == 0:
            print(f"    {idx} / {len(fires_roads)} fires processed")

        mx, my = to_mollweide.transform(row.geometry.x, row.geometry.y)
        #Convert Mollweide coords to row/col index in the raster array, c column, r row
        c = int((mx - transform.c) / transform.a)
        r = int((my - transform.f) / transform.e)

        if not (0 <= r < data.shape[0] and 0 <= c < data.shape[1]): #Skip if fire falls outside the mosaic bounds
            continue

        pop = data[r, c] #Raw population
        fires_roads.at[idx, f'pop_density_{suffix}'] = pop / cell_sqkm

        #For each threshold, search outward ring by ring until found
        for label, threshold in THRESHOLDS.items():
            dist_cells = dist_to_threshold(data, r, c, cell_sqkm, threshold, MAX_K)
            fires_roads.at[idx, f'dist_{label}_km_{suffix}'] = (
                dist_cells * cell_m / 1000
                if dist_cells is not None else None
            )

fires_roads.to_csv('fires_with_weather_roads_pop.csv', index=False)
print(f"Complete, shape: {fires_roads.shape}")
print(fires_roads[['FIRE_NAME', 'FIRE_SIZE', 'pop_density_100m', 'dist_urban_km_100m', 'dist_rural_km_100m']].head(10))