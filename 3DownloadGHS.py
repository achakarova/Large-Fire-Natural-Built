import os
import zipfile
import requests

os.chdir("GridMetData") #Change directory!
GHS_EPOCHS = [1995, 2025] #years to download
TILES = ["R4_C8", "R4_C9", "R5_C8", "R5_C9", "R6_C8"] #Tiles selected
GHS_DIR = "GHS_Population" #Folder
os.makedirs(GHS_DIR, exist_ok=True)

def download_ghs_tile(epoch, tile, resolution=100): #Single tile for selected yr and res
    res_str = str(resolution)
    filename = f"GHS_POP_E{epoch}_GLOBE_R2023A_54009_{res_str}_V1_0_{tile}.tif"
    outpath = os.path.join(GHS_DIR, filename) #Returns path to the .tif file, or None if download fails.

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
    r = requests.get(url, stream=True)
    if r.status_code != 200:
        print(f"Failed: {url} — status {r.status_code}")
        return None

    with open(zip_path, 'wb') as f: #loop writes each chunk to disk
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"Unzipping...")
    with zipfile.ZipFile(zip_path, 'r') as z: #opens the downloaded ZIP for reading.
        z.extractall(GHS_DIR)
    os.remove(zip_path) #Deletes zip after extraction
    print(f"Done: {filename}")
    return outpath

for epoch in GHS_EPOCHS:
    for tile in TILES:
        download_ghs_tile(epoch, tile, resolution=100)
        download_ghs_tile(epoch, tile, resolution=1000)

print("All GHS tiles downloaded!")