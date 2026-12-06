"""Small helpers shared by the pipeline scripts.

Tiles are identified by "EEEE-NNNN", the LV95 (EPSG:2056) coordinates in km of
their south-west corner, the same naming swisstopo uses for both products.
"""

import zipfile
from pathlib import Path

import laspy
import requests
from rasterio.warp import transform
from tqdm import tqdm

import config


# --- Tile geometry -----------------------------------------------------------

def tile_bounds(tile_id):
    """Return the LV95 bounds (xmin, ymin, xmax, ymax) in metres of a 1 km tile."""
    east_km, north_km = (int(value) for value in tile_id.split("-"))
    return east_km * 1000, north_km * 1000, (east_km + 1) * 1000, (north_km + 1) * 1000


def tile_center_wgs84(tile_id):
    """Return (lon, lat) in WGS84 of the tile centre (the STAC API searches in WGS84)."""
    xmin, ymin, xmax, ymax = tile_bounds(tile_id)
    lons, lats = transform("EPSG:2056", "EPSG:4326", [(xmin + xmax) / 2], [(ymin + ymax) / 2])
    return lons[0], lats[0]


# --- swisstopo STAC API ------------------------------------------------------

def stac_items(collection, tile_id):
    """Return {year: item} with every STAC item of `collection` for the given tile.

    Searches a ~1 m box around the tile centre, which only intersects this tile,
    and keeps the items whose id ends with the tile id
    (e.g. "swisssurface3d_2024_2697-1261" -> year 2024).
    """
    lon, lat = tile_center_wgs84(tile_id)
    eps = 1e-5  # degrees, ~1 m
    params = {"bbox": f"{lon - eps},{lat - eps},{lon + eps},{lat + eps}", "limit": 100}
    response = requests.get(f"{config.STAC_URL}/collections/{collection}/items",
                            params=params, timeout=60)
    response.raise_for_status()
    items = [f for f in response.json()["features"] if f["id"].endswith("_" + tile_id)]
    return {int(item["id"].split("_")[1]): item for item in items}


def campaign_tiles(min_year):
    """Return the sorted ids of every swissSURFACE3D tile with LiDAR from `min_year` on.

    Pages through the STAC /search endpoint (~160 requests, about 1 min).
    """
    url = f"{config.STAC_URL}/search"
    params = {"collections": config.LIDAR_COLLECTION,
              "datetime": f"{min_year}-01-01T00:00:00Z/..", "limit": 100}
    tiles = set()
    while url:
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        page = response.json()
        tiles.update(item["id"].rsplit("_", 1)[1] for item in page["features"])
        next_links = [link["href"] for link in page["links"] if link["rel"] == "next"]
        url, params = (next_links[0], None) if next_links else (None, None)  # next link has the query
    return sorted(tiles)


def select_pair(lidar_years, image_years):
    """Return the (lidar_year, image_year) pair with the smallest year gap, or None.

    Only LiDAR years >= config.MIN_LIDAR_YEAR and gaps <= config.MAX_YEAR_GAP
    are allowed (DECISIONS.md D11); None means the tile has no valid pair.
    On ties the most recent pair wins (D7).
    """
    pairs = [(ly, iy) for ly in lidar_years for iy in image_years
             if ly >= config.MIN_LIDAR_YEAR and abs(ly - iy) <= config.MAX_YEAR_GAP]
    if not pairs:
        return None
    return min(pairs, key=lambda p: (abs(p[0] - p[1]), -p[0], -p[1]))


def lidar_url(item):
    """Return the URL of the point cloud file of a swissSURFACE3D item (one asset per item)."""
    (asset,) = item["assets"].values()
    return asset["href"]


def image_url(item, gsd):
    """Return the URL of the GeoTIFF with resolution `gsd` (metres) of a SWISSIMAGE item."""
    return next(a["href"] for a in item["assets"].values() if float(a["gsd"]) == gsd)


# --- Download ----------------------------------------------------------------

def download_file(url, dest_dir):
    """Download `url` into `dest_dir` and return the local path.

    Skipped if the file already exists. The data is first written to a ".part"
    file and renamed at the end, so an interrupted download never looks complete.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / url.rsplit("/", 1)[-1]
    if path.exists():
        print(f"exists, skipped: {path.name}")
        return path

    tmp_path = path.with_name(path.name + ".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", 0))
        with open(tmp_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                             desc=path.name) as bar:
            for chunk in response.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp_path.rename(path)
    return path


# --- Files -------------------------------------------------------------------

def tile_output_paths(tile_id):
    """Return the (points, images, metadata) output paths of one tile (DECISIONS.md D21)."""
    folder = config.PATCH_TILES_DIR
    return (folder / f"{tile_id}_points.npz", folder / f"{tile_id}_images.npz",
            folder / f"{tile_id}_meta.csv")


# --- Reading -----------------------------------------------------------------

def read_point_cloud(path):
    """Read a LAS / LAZ / COPC file and return a laspy LasData object.

    swisstopo delivers campaigns up to 2023 as a zip holding one uncompressed .las:
    that file is read directly from the zip, in memory (DECISIONS.md D10).
    """
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as stream:
            return laspy.read(stream)
    return laspy.read(path)
