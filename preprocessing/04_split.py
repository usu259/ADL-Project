"""Step 7: geographic train / val / test split (DECISIONS.md D23).

Tiles are grouped in 10 x 10 km blocks. Whole blocks are assigned at random
(fixed seed) to test, then val, until each holds round(15 %) of the tiles; the
remaining blocks go to train (~70 %). Every patch inherits the split of its tile,
so no area is shared between splits (no spatial leakage).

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


def block_id(tile_id):
    """Return the id 'EEEE-NNNN' (km, south-west corner) of the split block containing a tile."""
    size = config.SPLIT_BLOCK_KM
    east_km, north_km = (int(value) for value in tile_id.split("-"))
    return f"{east_km // size * size}-{north_km // size * size}"


def assign_splits(tile_ids):
    """Return a Series tile_id -> split, assigning whole blocks at random (D23)."""
    blocks = pd.Series([block_id(t) for t in tile_ids], index=tile_ids)
    block_sizes = blocks.value_counts()
    targets = {split: round(fraction * len(tile_ids))
               for split, fraction in config.SPLIT_FRACTIONS.items() if split != "train"}
    counts = dict.fromkeys(targets, 0)
    split_of_block = {}
    for block in np.random.default_rng(config.SEED).permutation(sorted(block_sizes.index)):
        split = next((s for s in targets if counts[s] < targets[s]), "train")
        if split != "train":
            counts[split] += block_sizes[block]
        split_of_block[block] = split
    return blocks.map(split_of_block)


def plot_split_map(tiles, path):
    """Save a map of the tiles (LV95 km) coloured by split, with the 10 km block grid."""
    east = tiles["tile_id"].str.split("-").str[0].astype(int)
    north = tiles["tile_id"].str.split("-").str[1].astype(int)
    fig, ax = plt.subplots(figsize=(9, 6))
    for split, color in config.SPLIT_COLORS.items():
        mask = tiles["split"] == split
        ax.scatter(east[mask] + 0.5, north[mask] + 0.5, s=25, marker="s", color=color,
                   label=f"{split} ({mask.sum()} tiles)")
    ax.set_xticks(range(east.min() // 10 * 10, east.max() + 11, config.SPLIT_BLOCK_KM), minor=True)
    ax.set_yticks(range(north.min() // 10 * 10, north.max() + 11, config.SPLIT_BLOCK_KM), minor=True)
    ax.grid(which="minor", linewidth=0.3, color="lightgrey")
    ax.set_aspect("equal")
    ax.set_xlabel("E (km, LV95)")
    ax.set_ylabel("N (km, LV95)")
    ax.set_title(f"Tiles by split ({config.SPLIT_BLOCK_KM} km blocks in grey)")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    """Assign the splits, update tiles.csv / patches.csv and save the split map."""
    tiles = pd.read_csv(config.TILES_CSV)
    tiles["split"] = assign_splits(tiles["tile_id"].tolist()).to_numpy()
    tiles.to_csv(config.TILES_CSV, index=False)
    print(tiles["split"].value_counts().to_string())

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
