"""Step 3: inspect the raw LiDAR file(s) and the orthophoto of one tile.

Prints, for every LiDAR file of the tile found in data/raw/lidar/:
  - LAS version, point format, point count and density
  - min / max / number of distinct values of every point attribute
  - class codes and their frequencies
  - return number distribution, intensity percentiles
  - acquisition dates, decoded from the per-point GPS time
and, for the orthophoto in data/raw/images/:
  - size, bands, resolution, CRS, bounds, compression, per-band statistics
  - share of pure black / white pixels (possible no-data)

Usage (from the project root):
    python preprocessing/02_inspect_tile.py                  # first tile of config.TILES
    python preprocessing/02_inspect_tile.py --tile 2697-1261
"""

import argparse

import numpy as np
import pandas as pd
import rasterio

import config
from common import read_point_cloud, tile_bounds

PATCH_SIZE_M = 50  # only used to estimate the points per patch (current plan, step 5)
GPS_EPOCH = np.datetime64("1980-01-06", "D")


# --- LiDAR -------------------------------------------------------------------

def attribute_table(las):
    """Return min, max and number of distinct values of every point attribute."""
    rows = []
    for name in las.point_format.dimension_names:
        # X/Y/Z are stored as scaled integers: report them in metres.
        values = np.asarray(getattr(las, name.lower()) if name in ("X", "Y", "Z") else las[name])
        is_int = np.issubdtype(values.dtype, np.integer) or values.dtype == bool
        rows.append({
            "attribute": name,
            "dtype": str(values.dtype),
            "min": values.min(),
            "max": values.max(),
            "n_distinct": pd.Series(values).nunique() if is_int else "-",
        })
    return pd.DataFrame(rows).set_index("attribute")


def class_frequencies(classification):
    """Return the count and percentage of every class code."""
    codes, counts = np.unique(np.asarray(classification), return_counts=True)
    return pd.DataFrame({"count": counts, "percent": 100 * counts / counts.sum()},
                        index=pd.Index(codes, name="class"))


def acquisition_days(las):
    """Return the number of points per acquisition day, or None if dates cannot be decoded.

    Dates can be decoded only for "adjusted standard GPS time" (bit 0 of the
    header's global encoding): seconds since the GPS epoch 1980-01-06 minus 1e9.
    """
    if not las.header.global_encoding.value & 1:
        return None  # GPS week time: no absolute date
    days = np.floor((np.asarray(las.gps_time) + 1e9) / 86400).astype("int64")
    day_numbers, counts = np.unique(days, return_counts=True)
    dates = GPS_EPOCH + day_numbers.astype("timedelta64[D]")
    return pd.Series(counts, index=pd.Index(dates, name="date"), name="points")


def describe_point_cloud(path, tile_id):
    """Print the full report of one LiDAR file."""
    las = read_point_cloud(path)
    header = las.header
    n_points = len(las.points)
    density = n_points / 1e6  # 1 km^2 tile -> points per m^2
    xmin, ymin, xmax, ymax = tile_bounds(tile_id)
    inside = ((las.x >= xmin) & (las.x < xmax) & (las.y >= ymin) & (las.y < ymax)).mean()

    print(f"\n{'=' * 80}\nLiDAR file: {path.name}\n{'=' * 80}")
    print(f"LAS {header.version}, point format {header.point_format.id}, "
          f"{n_points:,} points, {density:.1f} pts/m2 "
          f"(~{density * PATCH_SIZE_M ** 2:,.0f} points per {PATCH_SIZE_M} x {PATCH_SIZE_M} m patch)")
    print(f"Points inside the tile bounds {tile_bounds(tile_id)}: {100 * inside:.2f} %")

    print("\nPoint attributes:")
    print(attribute_table(las).to_string())

    print("\nClass codes:")
    print(class_frequencies(las.classification).to_string(float_format="%.2f"))

    print("\nReturns (percent of points):")
    returns = pd.DataFrame({
        "return_number": pd.Series(np.asarray(las.return_number)).value_counts(normalize=True),
        "number_of_returns": pd.Series(np.asarray(las.number_of_returns)).value_counts(normalize=True),
    }).sort_index().fillna(0) * 100
    print(returns.to_string(float_format="%.2f"))

    percentiles = np.percentile(np.asarray(las.intensity), [0, 1, 50, 99, 100])
    print("\nIntensity percentiles (0, 1, 50, 99, 100):", percentiles.astype(int).tolist())

    days = acquisition_days(las)
    print("\nAcquisition dates (from GPS time):")
    print("  cannot be decoded (GPS week time)" if days is None else days.to_string())


# --- Orthophoto --------------------------------------------------------------

def describe_image(path):
    """Print the full report of one orthophoto GeoTIFF."""
    with rasterio.open(path) as src:
        print(f"\n{'=' * 80}\nImage file: {path.name}\n{'=' * 80}")
        print(f"{src.width} x {src.height} px, {src.count} bands, {src.dtypes[0]}, "
              f"resolution {src.res} m, CRS {src.crs}")
        print(f"Bounds: {tuple(src.bounds)}")
        print(f"Compression: {src.compression}, nodata: {src.nodata}, "
              f"band colours: {[c.name for c in src.colorinterp]}")
        image = src.read()  # (bands, rows, cols)

    stats = pd.DataFrame({
        "mean": image.mean(axis=(1, 2)),
        "std": image.std(axis=(1, 2)),
        "min": image.min(axis=(1, 2)),
        "max": image.max(axis=(1, 2)),
    }, index=pd.Index(range(1, image.shape[0] + 1), name="band"))
    print(stats.to_string(float_format="%.1f"))
    print(f"Pure black pixels: {100 * np.all(image == 0, axis=0).mean():.3f} %, "
          f"pure white pixels: {100 * np.all(image == 255, axis=0).mean():.3f} %")


def main():
    """Inspect every raw LiDAR file and orthophoto of one tile."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tile", default=config.TILES[0], help="tile id 'EEEE-NNNN'")
    args = parser.parse_args()

    for path in sorted(config.RAW_LIDAR_DIR.glob(f"*_{args.tile}_*")):
        describe_point_cloud(path, args.tile)
    for path in sorted(config.RAW_IMAGE_DIR.glob(f"*_{args.tile}_*")):
        describe_image(path)


if __name__ == "__main__":
    main()
