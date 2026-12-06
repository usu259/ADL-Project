"""Steps 5-6: extract co-located LiDAR / orthophoto patches, tile by tile, and save them.

For every tile of data/tiles.csv: download the raw files, extract the patches,
save them, then delete the raw files (DECISIONS.md D6, D21). Tiles already saved
are skipped, so an interrupted run can simply be restarted.

For every cell of a fixed, non-overlapping 50 x 50 m grid over the 1 km tile
(D12-D20):
  - points: 1024 real (non-synthetic) points sampled at random, stored as
    [x, y, z, intensity, return_number, number_of_returns]; x, y relative to the
    patch centre and z relative to the patch's lowest point, all divided by 25 m;
    intensity scaled to [0, 1]
  - image: the 500 x 500 px orthophoto window averaged down to 224 x 224 RGB
  - labels: class-group fractions, point-based and top-view (1 m cells)
Patches with fewer than 1024 real points or more than 1 % pure black / white
pixels are skipped.

Output (D21), in data/processed/:
    tiles/<tile>_points.npz   points (P, 1024, 6) float32, patch_id, feature_names
    tiles/<tile>_images.npz   images (P, 224, 224, 3) uint8, patch_id
    tiles/<tile>_meta.csv     one row per patch (written last = tile complete)
    patches.csv               all per-tile tables concatenated (rebuilt at every run)

Usage (from the project root, after 01_select_tiles.py):
    python preprocessing/03_extract_patches.py                    # every tile of tiles.csv
    python preprocessing/03_extract_patches.py --tiles 2697-1261 --keep-raw
"""

import argparse
import time

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

import config
from common import download_file, read_point_cloud, tile_bounds, tile_output_paths

GRID = 1000 // config.PATCH_SIZE  # patches per tile side


# --- Points ------------------------------------------------------------------

def load_points(path):
    """Read a LiDAR file and return its real (non-synthetic) points as a dict of arrays."""
    las = read_point_cloud(path)
    real = ~np.asarray(las.synthetic).astype(bool)
    names = ["x", "y", "z", "intensity", "return_number", "number_of_returns", "classification"]
    return {name: np.asarray(getattr(las, name))[real] for name in names}


def group_points_by_patch(x, y, tile_id):
    """Return, for each of the GRID x GRID patches, the indices of the points inside it.

    Patch k covers column i = k // GRID (west -> east) and row j = k % GRID (south -> north).
    """
    xmin, ymin, _, _ = tile_bounds(tile_id)
    col = np.clip(((x - xmin) // config.PATCH_SIZE).astype(int), 0, GRID - 1)
    row = np.clip(((y - ymin) // config.PATCH_SIZE).astype(int), 0, GRID - 1)
    key = col * GRID + row
    order = np.argsort(key, kind="stable")
    counts = np.bincount(key, minlength=GRID * GRID)
    return np.split(order, np.cumsum(counts)[:-1])


def point_features(points, idx, center_x, center_y, rng):
    """Sample N_POINTS of a patch at random; return the (N_POINTS, 6) float32 features (D16, D17)."""
    pick = rng.choice(idx, config.N_POINTS, replace=False)
    z_min = points["z"][idx].min()  # lowest point of the whole patch, not only of the sample
    features = np.column_stack([
        (points["x"][pick] - center_x) / config.COORD_SCALE,
        (points["y"][pick] - center_y) / config.COORD_SCALE,
        (points["z"][pick] - z_min) / config.COORD_SCALE,
        points["intensity"][pick] / 65535,
        points["return_number"][pick],
        points["number_of_returns"][pick],
    ])
    return features.astype(np.float32)


# --- Labels ------------------------------------------------------------------

def group_fractions(classes):
    """Return the share of each class group (config.CLASS_GROUPS + 'other') among `classes`."""
    fractions = {group: np.isin(classes, codes).mean() for group, codes in config.CLASS_GROUPS.items()}
    fractions["other"] = max(0.0, 1.0 - sum(fractions.values()))
    return fractions


def top_view_classes(x, y, z, classes, xmin, ymin):
    """Return the class of the highest point of every occupied TOPVIEW_CELL x TOPVIEW_CELL cell."""
    n = int(config.PATCH_SIZE / config.TOPVIEW_CELL)
    cx = np.clip(((x - xmin) // config.TOPVIEW_CELL).astype(int), 0, n - 1)
    cy = np.clip(((y - ymin) // config.TOPVIEW_CELL).astype(int), 0, n - 1)
    cell = cx * n + cy
    order = np.lexsort((z, cell))  # sorted by cell, then by height
    is_highest = np.r_[cell[order][1:] != cell[order][:-1], True]
    return classes[order[is_highest]]


# --- Image -------------------------------------------------------------------

def image_crop(src, xmin, ymin, xmax, ymax):
    """Read a patch window of the orthophoto, averaged down to IMAGE_SIZE; return (H, W, 3) uint8.

    Only bands 1-3 (red, green, blue) are read: some SWISSIMAGE files (e.g. 2026)
    have a 4th, near-infrared band.
    """
    window = from_bounds(xmin, ymin, xmax, ymax, transform=src.transform)
    crop = src.read([1, 2, 3], window=window, out_shape=(3, config.IMAGE_SIZE, config.IMAGE_SIZE),
                    resampling=Resampling.average)
    return crop.transpose(1, 2, 0)


def nodata_fraction(image):
    """Return the share of pixels that are pure black or pure white in all bands."""
    return (np.all(image == 0, axis=2) | np.all(image == 255, axis=2)).mean()


# --- Tile --------------------------------------------------------------------

def extract_tile(tile):
    """Extract every valid patch of one tile (`tile` is a row of data/tiles.csv).

    Returns (points, images, metadata, skipped):
    points (P, N_POINTS, 6) float32, images (P, IMAGE_SIZE, IMAGE_SIZE, 3) uint8,
    metadata DataFrame with one row per kept patch, skipped = counts per reason.
    """
    tile_id = tile["tile_id"]
    rng = np.random.default_rng([config.SEED, *map(int, tile_id.split("-"))])
    points = load_points(config.RAW_LIDAR_DIR / tile["lidar_url"].rsplit("/", 1)[-1])
    patch_idx = group_points_by_patch(points["x"], points["y"], tile_id)
    tile_xmin, tile_ymin, _, _ = tile_bounds(tile_id)

    point_arrays, images, rows = [], [], []
    skipped = {"too_few_points": 0, "image_nodata": 0}
    with rasterio.open(config.RAW_IMAGE_DIR / tile["image_url"].rsplit("/", 1)[-1]) as src:
        for k, idx in enumerate(patch_idx):
            i, j = divmod(k, GRID)
            xmin = tile_xmin + i * config.PATCH_SIZE
            ymin = tile_ymin + j * config.PATCH_SIZE
            xmax, ymax = xmin + config.PATCH_SIZE, ymin + config.PATCH_SIZE
            if len(idx) < config.N_POINTS:
                skipped["too_few_points"] += 1
                continue
            image = image_crop(src, xmin, ymin, xmax, ymax)
            if nodata_fraction(image) > config.MAX_NODATA_FRACTION:
                skipped["image_nodata"] += 1
                continue

            center_x, center_y = xmin + config.PATCH_SIZE / 2, ymin + config.PATCH_SIZE / 2
            classes = points["classification"][idx]
            top = top_view_classes(points["x"][idx], points["y"][idx], points["z"][idx],
                                   classes, xmin, ymin)
            point_arrays.append(point_features(points, idx, center_x, center_y, rng))
            images.append(image)
            rows.append({
                "patch_id": f"{tile_id}_{i:02d}_{j:02d}",
                "tile_id": tile_id,
                "center_x": center_x,
                "center_y": center_y,
                "n_points": len(idx),
                "lidar_year": tile["lidar_year"],
                "image_year": tile["image_year"],
                "year_gap": tile["year_gap"],
                **{f"frac_point_{g}": v for g, v in group_fractions(classes).items()},
                **{f"frac_top_{g}": v for g, v in group_fractions(top).items()},
            })

    shape_points = (0, config.N_POINTS, len(config.POINT_FEATURES))
    shape_images = (0, config.IMAGE_SIZE, config.IMAGE_SIZE, 3)
    return (np.stack(point_arrays) if rows else np.empty(shape_points, np.float32),
            np.stack(images) if rows else np.empty(shape_images, np.uint8),
            pd.DataFrame(rows), skipped)


# --- Saving ------------------------------------------------------------------

def save_tile(tile_id, points, images, metadata):
    """Save the patches of one tile (D21).

    The metadata CSV is written last: its presence marks a complete tile.
    """
    points_path, images_path, meta_path = tile_output_paths(tile_id)
    points_path.parent.mkdir(parents=True, exist_ok=True)
    patch_ids = metadata["patch_id"].to_numpy(dtype=str) if len(metadata) else np.array([], dtype=str)
    np.savez_compressed(points_path, points=points, patch_id=patch_ids,
                        feature_names=np.array(config.POINT_FEATURES))
    np.savez_compressed(images_path, images=images, patch_id=patch_ids)
    metadata.to_csv(meta_path, index=False)


def build_patch_table():
    """Concatenate every per-tile metadata CSV into data/processed/patches.csv and return it.

    If tiles.csv already has a `split` column (04_split.py), it is copied to the patches.
    """
    files = sorted(config.PATCH_TILES_DIR.glob("*_meta.csv"))
    tables = [pd.read_csv(f) for f in files if f.stat().st_size > 0]  # empty = no patch kept
    patches = pd.concat(tables, ignore_index=True)
    tiles = pd.read_csv(config.TILES_CSV)
    if "split" in tiles.columns:
        patches["split"] = patches["tile_id"].map(tiles.set_index("tile_id")["split"])
    patches.to_csv(config.PATCHES_CSV, index=False)
    return patches


def process_tile(tile, keep_raw=False):
    """Download, extract, save and (unless `keep_raw`) delete the raw files of one tile."""
    lidar_path = download_file(tile["lidar_url"], config.RAW_LIDAR_DIR)
    image_path = download_file(tile["image_url"], config.RAW_IMAGE_DIR)
    start = time.time()
    points, images, metadata, skipped = extract_tile(tile)
    save_tile(tile["tile_id"], points, images, metadata)
    print(f"{tile['tile_id']}: kept {len(metadata)} patches, skipped {skipped}, "
          f"{time.time() - start:.0f} s")
    if not keep_raw:
        lidar_path.unlink()
        image_path.unlink()


def main():
    """Process every tile of data/tiles.csv (or --tiles), then rebuild patches.csv."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiles", nargs="+", help="tile ids to process (default: all of tiles.csv)")
    parser.add_argument("--keep-raw", action="store_true",
                        help="keep the raw files after extraction (default: delete them, D6)")
    args = parser.parse_args()

    tiles = pd.read_csv(config.TILES_CSV)
    if args.tiles:
        tiles = tiles[tiles["tile_id"].isin(args.tiles)]
    for _, tile in tiles.iterrows():
        if tile_output_paths(tile["tile_id"])[2].exists():
            print(f"{tile['tile_id']}: already saved, skipped")
            continue
        process_tile(tile, args.keep_raw)

    patches = build_patch_table()
    print(f"Wrote {config.PATCHES_CSV}: {len(patches)} patches from "
          f"{patches['tile_id'].nunique()} tiles")


if __name__ == "__main__":
    main()
