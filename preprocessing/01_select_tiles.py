"""Step 2: select the LiDAR + orthophoto pair of each tile (swisstopo STAC API).

For each tile, picks the (LiDAR year, image year) pair with the smallest gap
(ties -> most recent, DECISIONS.md D7), using only LiDAR from 2024 on and gaps of
at most 1 year (D11); tiles without such a pair are skipped. Writes one row per
kept tile (years + file URLs) to data/tiles.csv, the input of 03_extract_patches.py.

With --random, the tiles are config.TILES plus random tiles of the whole 2024+
LiDAR campaign (fixed seed), until config.N_RANDOM_TILES tiles have a valid pair
(D22). The resulting tiles.csv is the reference list of the dataset.

The raw files are normally downloaded one tile at a time by 03_extract_patches.py
(download, extract, delete: D6, D21). Use --download to fetch them now, e.g. to
inspect a tile with 02_inspect_tile.py. Files that already exist are skipped.
Re-running this script overwrites tiles.csv: run 04_split.py again afterwards.

Usage (from the project root):
    python preprocessing/01_select_tiles.py --random            # the dataset: 50 random tiles
    python preprocessing/01_select_tiles.py                     # only the tiles of config.TILES
    python preprocessing/01_select_tiles.py --tiles 2697-1261 2697-1262
    python preprocessing/01_select_tiles.py --download          # also download the raw files
    python preprocessing/01_select_tiles.py --download --all-lidar-years   # every LiDAR campaign
"""

import argparse

import numpy as np
import pandas as pd

import config
from common import campaign_tiles, download_file, image_url, lidar_url, select_pair, stac_items


def select_tile(tile_id, download=False, all_lidar_years=False):
    """Return the tiles.csv row of one tile, or None if it has no valid LiDAR/image pair.

    With `download`, the paired files are downloaded to data/raw/; with
    `all_lidar_years`, every LiDAR campaign of the tile too (to compare campaigns).
    """
    lidar_items = stac_items(config.LIDAR_COLLECTION, tile_id)
    image_items = stac_items(config.IMAGE_COLLECTION, tile_id)
    pair = select_pair(lidar_items, image_items)
    print(f"{tile_id}: LiDAR years {sorted(lidar_items)}, image years {sorted(image_items)} -> "
          + (f"pair {pair[0]}/{pair[1]}" if pair else "no valid pair, skipped"))
    if pair is None:
        return None

    lidar_year, image_year = pair
    row = {
        "tile_id": tile_id,
        "lidar_year": lidar_year,
        "image_year": image_year,
        "year_gap": abs(lidar_year - image_year),
        "lidar_url": lidar_url(lidar_items[lidar_year]),
        "image_url": image_url(image_items[image_year], config.IMAGE_GSD),
    }
    if download:
        for year in (sorted(lidar_items) if all_lidar_years else [lidar_year]):
            download_file(lidar_url(lidar_items[year]), config.RAW_LIDAR_DIR)
        download_file(row["image_url"], config.RAW_IMAGE_DIR)
    return row


def select_random_tiles(n_tiles):
    """Return the tiles.csv rows of config.TILES plus random 2024+ tiles, `n_tiles` in total (D22)."""
    candidates = campaign_tiles(config.MIN_LIDAR_YEAR)
    print(f"{len(candidates)} tiles with LiDAR from {config.MIN_LIDAR_YEAR} on")
    shuffled = np.random.default_rng(config.SEED).permutation(candidates)
    order = list(config.TILES) + [str(t) for t in shuffled if t not in config.TILES]
    rows = []
    for tile_id in order:
        row = select_tile(tile_id)
        if row is not None:
            rows.append(row)
        if len(rows) == n_tiles:
            break
    return rows


def main():
    """Parse the arguments, select the tiles and write data/tiles.csv."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--random", action="store_true",
                        help=f"select config.TILES + random 2024+ tiles, {config.N_RANDOM_TILES} in total")
    parser.add_argument("--tiles", nargs="+", default=config.TILES,
                        help="tile ids 'EEEE-NNNN' (default: config.TILES)")
    parser.add_argument("--download", action="store_true",
                        help="also download the raw files of the selected pairs")
    parser.add_argument("--all-lidar-years", action="store_true",
                        help="with --download: every LiDAR campaign of each tile, not only the paired one")
    args = parser.parse_args()

    if args.random:
        rows = select_random_tiles(config.N_RANDOM_TILES)
    else:
        rows = [select_tile(t, args.download, args.all_lidar_years) for t in args.tiles]
    tiles = pd.DataFrame([row for row in rows if row is not None])
    if tiles.empty:
        print("No tile has a valid LiDAR/image pair: nothing written.")
        return
    config.TILES_CSV.parent.mkdir(parents=True, exist_ok=True)
    tiles.to_csv(config.TILES_CSV, index=False)
    print(tiles.drop(columns=["lidar_url", "image_url"]).to_string(index=False))
    print(f"Wrote {config.TILES_CSV}")


if __name__ == "__main__":
    main()
