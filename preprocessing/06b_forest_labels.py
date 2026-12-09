"""Forest-type label of the patches (DECISIONS.md D40).

The Swiss National Forest Inventory publishes a 10 m raster of Switzerland
("Waldmischungsgrad LFI", modelled from Sentinel-1/2 images): every forest cell holds
the share of deciduous trees, 0-100 %, and cells without forest are empty. Its grid
is aligned with ours, so a 50 m patch covers exactly 5 x 5 cells.

For every patch of patches.csv the script counts the forest cells and averages
their share of deciduous trees. Output, data/forest_mix.csv (versioned):
    patch_id       as in patches.csv, same order
    forest_cells   how many of the 25 cells are forest
    deciduous      mean share of deciduous trees in the forest cells, 0-1
                   (empty if the patch has no forest cell)

The raster (171 MB) is downloaded to data/raw/ if it is not there yet.
Run from the project root:  python preprocessing/06b_forest_labels.py
"""

import pandas as pd
import rasterio
from rasterio.windows import from_bounds

import config
from common import download_file


def forest_label(raster, center_x, center_y):
    """Return (number of forest cells, mean deciduous share 0-1) of the patch centred there."""
    half = config.PATCH_SIZE / 2
    window = from_bounds(center_x - half, center_y - half, center_x + half, center_y + half,
                         raster.transform)
    cells = raster.read(1, window=window)
    assert cells.shape == (5, 5), "the patch does not cover 5 x 5 raster cells"
    forest = cells[cells != raster.nodata]
    return len(forest), forest.mean() / 100 if len(forest) else None


def main():
    raster_path = download_file(config.FOREST_MIX_URL, config.DATA_DIR / "raw")
    patches = pd.read_csv(config.PATCHES_CSV)
    with rasterio.open(raster_path) as raster:
        labels = [forest_label(raster, x, y)
                  for x, y in zip(patches["center_x"], patches["center_y"])]
    out = pd.DataFrame(labels, columns=["forest_cells", "deciduous"])
    out.insert(0, "patch_id", patches["patch_id"])
    out.to_csv(config.FOREST_MIX_CSV, index=False)

    for min_cells in (1, 13, 25):
        forest = out[out["forest_cells"] >= min_cells]
        print(f"at least {min_cells:2d} forest cells: {len(forest):5d} patches, "
              f"mean deciduous share {forest['deciduous'].mean():.1%}")
    print(f"Saved {config.FOREST_MIX_CSV}")


if __name__ == "__main__":
    main()
