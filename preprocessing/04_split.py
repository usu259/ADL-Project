"""Step 7: geographic train / val / test split (DECISIONS.md D23, D28).

Tiles closer than 10 km to each other, directly or through a chain of other
tiles, form a group. Whole groups are assigned at random (fixed seed) to test,
then val, until each holds round(15 %) of the tiles; the remaining groups go to
train (~70 %). So two tiles of different splits are always at least 10 km apart
(centre to centre), and every patch inherits the split of its tile: no area is
shared between splits (no spatial leakage).

Writes a `split` column to data/tiles.csv and, if it exists, to
data/processed/patches.csv, and saves a map of the split to figures/split_map.png.
Can run before or after 03_extract_patches.py (which copies the split too).

Usage (from the project root, after 01_select_tiles.py):
    python preprocessing/04_split.py
"""

import matplotlib
matplotlib.use("Agg")  # write figures without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402


def tile_distances(tile_ids):
    """Return the (n, n) matrix of distances in km between the tile centres."""
    corners = np.array([[int(value) for value in tile_id.split("-")] for tile_id in tile_ids])
    east, north = corners[:, 0], corners[:, 1]
    return np.hypot(east[:, None] - east[None, :], north[:, None] - north[None, :])


def distance_groups(tile_ids):
    """Return a Series tile_id -> group id, grouping the tiles that are close to each other.

    Two tiles are in the same group if they are closer than SPLIT_MIN_DISTANCE_KM,
    directly or through a chain of other tiles. So two tiles of different groups
    are always at least SPLIT_MIN_DISTANCE_KM apart. The group id is the first
    (smallest) tile id of the group.
    """
    tile_ids = sorted(tile_ids)
    close = tile_distances(tile_ids) < config.SPLIT_MIN_DISTANCE_KM
    group = np.arange(len(tile_ids))
    while True:  # every tile takes the smallest group number among its close tiles
        merged = np.array([group[row].min() for row in close])
        if np.array_equal(merged, group):
            break
        group = merged
    return pd.Series([tile_ids[g] for g in group], index=tile_ids)


def assign_splits(tile_ids):
    """Return a Series tile_id -> split, assigning whole distance groups at random (D28)."""
    groups = distance_groups(tile_ids)
    group_sizes = groups.value_counts()
    targets = {split: round(fraction * len(groups))
               for split, fraction in config.SPLIT_FRACTIONS.items() if split != "train"}
    counts = dict.fromkeys(targets, 0)
    split_of_group = {}
    for group in np.random.default_rng(config.SEED).permutation(sorted(group_sizes.index)):
        split = next((s for s in targets if counts[s] < targets[s]), "train")
        if split != "train":
            counts[split] += group_sizes[group]
        split_of_group[group] = split
    return groups.map(split_of_group)


def min_distance_between_splits(tiles):
    """Return the smallest distance in km between two tiles of different splits."""
    distances = tile_distances(tiles["tile_id"])
    split = tiles["split"].to_numpy()
    return distances[split[:, None] != split[None, :]].min()


def plot_split_map(tiles, path):
    """Save a map of the tiles (LV95 km) coloured by split."""
    east = tiles["tile_id"].str.split("-").str[0].astype(int)
    north = tiles["tile_id"].str.split("-").str[1].astype(int)
    fig, ax = plt.subplots(figsize=(9, 6))
    for split, color in config.SPLIT_COLORS.items():
        mask = tiles["split"] == split
        ax.scatter(east[mask] + 0.5, north[mask] + 0.5, s=25, marker="s", color=color,
                   label=f"{split} ({mask.sum()} tiles)")
    ax.grid(linewidth=0.3, color="lightgrey")
    ax.set_axisbelow(True)
    ax.set_aspect("equal")
    ax.set_xlabel("E (km, LV95)")
    ax.set_ylabel("N (km, LV95)")
    ax.set_title(f"Tiles by split: closest tiles of different splits are "
                 f"{min_distance_between_splits(tiles):.1f} km apart\n"
                 "(the markers are larger than the 1 km tiles)", fontsize=11)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    """Assign the splits, check their distance, update tiles.csv / patches.csv, save the map."""
    tiles = pd.read_csv(config.TILES_CSV)
    tiles["split"] = tiles["tile_id"].map(assign_splits(tiles["tile_id"]))
    distance = min_distance_between_splits(tiles)
    if distance < config.SPLIT_MIN_DISTANCE_KM:
        raise ValueError(f"Tiles of different splits are only {distance:.1f} km apart")
    tiles.to_csv(config.TILES_CSV, index=False)
    print(tiles["split"].value_counts().to_string())
    print(f"Closest tiles of different splits: {distance:.1f} km apart "
          f"(minimum {config.SPLIT_MIN_DISTANCE_KM} km)")

    if config.PATCHES_CSV.exists():
        patches = pd.read_csv(config.PATCHES_CSV)
        patches["split"] = patches["tile_id"].map(tiles.set_index("tile_id")["split"])
        patches.to_csv(config.PATCHES_CSV, index=False)
        print(f"Updated {config.PATCHES_CSV}: patches per split "
              f"{patches['split'].value_counts().to_dict()}")

    map_path = config.FIGURES_DIR / "split_map.png"
    plot_split_map(tiles, map_path)
    print(f"Saved {map_path}")


if __name__ == "__main__":
    main()
