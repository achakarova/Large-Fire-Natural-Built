###GHS POPULATION DOWNLOAD, MOSAICS AND SETTLEMENT DISTANCES
import os
import argparse
import zipfile
import shutil
from contextlib import ExitStack
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from pyproj import Transformer

GHS_EPOCHS = [1990, 1995, 2000, 2005, 2010, 2015, 2020]
TILES = ["R4_C8", "R4_C9", "R5_C8", "R5_C9", "R6_C8"] #tiles
GHS_DIR = "GHS_Population" #folder with downloaded .tif tiles
MOSAIC_DIR = "GHS_Mosaics" #merged mosaics folder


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

###DOWNLOAD GHS TILES
def download_ghs_tile(epoch, tile, resolution=100): #Single tile for selected yr and res
    res_str = str(resolution)
    filename = f"GHS_POP_E{epoch}_GLOBE_R2023A_54009_{res_str}_V1_0_{tile}.tif"
    outpath = os.path.join(GHS_DIR, filename) #Path to the extracted .tif tile

    if os.path.exists(outpath):
        print(f"Already exists: {filename}")
        return outpath

    url = (
        f"https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
        f"GHS_POP_GLOBE_R2023A/GHS_POP_E{epoch}_GLOBE_R2023A_54009_{res_str}/"
        f"V1-0/tiles/GHS_POP_E{epoch}_GLOBE_R2023A_54009_{res_str}_V1_0_{tile}.zip"
    )
    zip_path = outpath.replace('.tif', '.zip')

    print(f"Downloading {filename}...")
    temp_path = outpath + '.part' #Only publish a complete extracted tile
    try:
        with requests.get(url, stream=True, timeout=(30, 120)) as r:
            r.raise_for_status()
            with open(zip_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

        print("Unzipping...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            #Locate the requested TIFF even if it is inside a folder in the archive
            members = [name for name in z.namelist() if os.path.basename(name) == filename]
            if len(members) != 1:
                raise FileNotFoundError(f"Expected one {filename} in {zip_path}")
            with z.open(members[0]) as source, open(temp_path, 'wb') as target:
                shutil.copyfileobj(source, target)
        with rasterio.open(temp_path) as src:
            if src.count != 1:
                raise ValueError(f"Unexpected band count in {filename}")
        os.replace(temp_path, outpath)
    finally:
        for path in [zip_path, temp_path]:
            if os.path.exists(path):
                os.remove(path)
    print(f"Done: {filename}")
    return outpath


def download_ghs(epochs, skip_mosaics=True):
    os.makedirs(GHS_DIR, exist_ok=True)
    for epoch in epochs:
        for res in [100, 1000]:
            mosaic_path = os.path.join(MOSAIC_DIR, f"GHS_POP_{epoch}_{res}m_mosaic.tif")
            if skip_mosaics and os.path.exists(mosaic_path): #Already merged, no need to download tiles
                continue
            for tile in TILES:
                download_ghs_tile(epoch, tile, resolution=res)

###MERGE GHS TILES
def build_mosaics(epochs):
    os.makedirs(MOSAIC_DIR, exist_ok=True)
    #Merge tiles into mosaics
    mosaic_files = {} #(epoch, res) -> path to merged .tif file
    for epoch in epochs:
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
            missing = [p for p in paths if not os.path.exists(p)]
            if missing:
                raise FileNotFoundError(f"Missing GHS tiles for {epoch} {res}m: {missing}. Run with --download first.")

            print(f"Merging {epoch} {res}m ({len(paths)} tiles)...")
            #Merge directly to disk in chunks; the raster values and first-valid-tile rule stay unchanged
            temp_path = mosaic_path + '.part.tif'
            try:
                with ExitStack() as stack:
                    srcs = [stack.enter_context(rasterio.open(p)) for p in paths]
                    merge(srcs, dst_path=temp_path, mem_limit=128,
                          dst_kwds={'driver': 'GTiff', 'BIGTIFF': 'IF_SAFER'})
                os.replace(temp_path, mosaic_path)
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            mosaic_files[(epoch, res)] = mosaic_path
            print(f"  Saved: {mosaic_path}")

    return mosaic_files

###POPULATION FEATURES
def add_population(mosaic_files):
    fires_roads = pd.read_csv('fires_with_weather_roads.csv', low_memory=False)
    fires_roads['geometry'] = gpd.GeoSeries.from_wkt(fires_roads['geometry']) #wkt string -> geometry
    fires_roads = gpd.GeoDataFrame(fires_roads, geometry='geometry', crs='EPSG:4326')
    fires_roads['DISCOVERY_DATE'] = pd.to_datetime(fires_roads['DISCOVERY_DATE'])
    fires_roads['ghs_epoch'] = fires_roads['DISCOVERY_DATE'].dt.year.apply(closest_epoch) #Assign epoch per fire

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
        np.clip(data, 0, None, out=data) #Remove any negative values without allocating a second full mosaic

        cell_sqkm = (cell_m / 1000) ** 2
        fires_subset = fires_roads[fires_roads['ghs_epoch'] == epoch]

        for idx, row in fires_subset.iterrows():
            if idx % 10000 == 0:
                print(f"    {idx} / {len(fires_roads)} fires processed")

            if row.geometry is None or row.geometry.is_empty:
                continue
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

        del data #Release this raster before loading the next epoch

    fires_roads.to_csv('fires_with_weather_roads_pop.csv', index=False)
    print(f"Complete, shape: {fires_roads.shape}")
    print(fires_roads[['FIRE_NAME', 'FIRE_SIZE', 'pop_density_100m', 'dist_urban_km_100m', 'dist_rural_km_100m']].head(10))

###RUN DOWNLOAD AND/OR POPULATION PROCESSING
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download GHS tiles, merge mosaics and calculate fire population features.')
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--download', action='store_true', help='Download missing tiles before merging and processing fires')
    stages.add_argument('--download-only', action='store_true', help='Download tiles only, without merging or processing fires')
    parser.add_argument('--mosaic-only', action='store_true', help='Merge tiles only, without processing fires; can be combined with --download')
    parser.add_argument('--download-epochs', nargs='+', type=int, help='Select GHS epochs for download-only or mosaic-only, e.g. 2025')
    args = parser.parse_args()
    if args.download_only and args.mosaic_only:
        parser.error('--download-only and --mosaic-only cannot be combined')
    if args.download_epochs and not (args.download_only or args.mosaic_only):
        parser.error('--download-epochs requires --download-only or --mosaic-only')
    if args.download_epochs and any(epoch not in range(1975, 2031, 5) for epoch in args.download_epochs):
        parser.error('GHS epochs must be five-year intervals from 1975 through 2030')

    os.chdir('/hickory/proj/zefflab/projects/FireData/GridMetData/')
    epochs = args.download_epochs or GHS_EPOCHS
    if args.download or args.download_only:
        download_ghs(epochs, skip_mosaics=not args.download_only)
    if not args.download_only:
        mosaic_files = build_mosaics(epochs)
        if not args.mosaic_only:
            add_population(mosaic_files)
