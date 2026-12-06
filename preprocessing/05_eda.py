"""Step 8: sanity checks and exploratory figures of the extracted patches (DECISIONS.md D24).

Reads data/processed/ (patches.csv and the per-tile npz files) and first checks
that the saved data is consistent:
  - patches.csv: unique patch ids, no missing values, class fractions summing to 1,
    a split for every patch
  - every tile: arrays and patches.csv have the same patches in the same order,
    expected shapes and dtypes, no NaN, x / y in [-1, 1], z >= 0,
    intensity in [0, 1], 1 <= return_number <= number_of_returns
A failed check stops the script with an error. Then it writes to figures/:
    patch_examples_random.png     8 random patches, each from a different tile
    patch_examples_by_class.png   one patch per dominant class group (top view)
    class_fractions.png           distribution of every class-group fraction
    class_fractions_by_split.png  mean class-group fractions per split
    split_counts.png              tiles and patches per split
    point_features.png            distribution of the 6 point features (sample)
    points_per_patch.png          number of real points per patch
Every example shows the image crop, the points seen from above and an oblique 3D
view, both coloured by height (the stored points carry no class, D17).

Usage (from the project root, after 03_extract_patches.py and 04_split.py):
    python preprocessing/05_eda.py                       # all tiles
    python preprocessing/05_eda.py --tiles 2697-1261     # quick test on one tile
"""

import argparse

import matplotlib
matplotlib.use("Agg")  # write figures without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import config  # noqa: E402
from common import tile_output_paths  # noqa: E402

GROUPS = [*config.CLASS_GROUPS, "other"]
SPLITS = list(config.SPLIT_COLORS)
N_EXAMPLES = 8           # random example patches
N_FEATURE_SAMPLE = 2000  # patches used for the point-feature histograms
DPI = 150
# Point-based vs top-view fractions: first two slots of the categorical palette.
METHOD_COLORS = {"point": "#257de0", "top": "#f47230"}
METHOD_LABELS = {"point": "share of points", "top": "top view (1 m cells)"}
# Height: one-hue sequential ramp, light (low) -> dark (high).
HEIGHT_CMAP = LinearSegmentedColormap.from_list("height", ["#b6d5f8", "#338ced", "#0e3d7e"])


# --- Loading -----------------------------------------------------------------

def load_tile(tile_id):
    """Return the saved arrays of one tile as a dict (points, images and their patch ids)."""
    points_path, images_path, _ = tile_output_paths(tile_id)
    with np.load(points_path) as f:
        arrays = {"points": f["points"], "point_ids": f["patch_id"],
                  "feature_names": f["feature_names"]}
    with np.load(images_path) as f:
        arrays.update(images=f["images"], image_ids=f["patch_id"])
    return arrays


# --- Checks ------------------------------------------------------------------

def check(condition, message):
    """Stop with an error showing `message` if `condition` is false."""
    if not condition:
        raise ValueError(f"Check failed: {message}")


def check_patch_table(patches):
    """Check patches.csv: unique ids, no missing value, fractions summing to 1, valid splits."""
    check(patches["patch_id"].is_unique, "duplicated patch_id in patches.csv")
    check(not patches.isna().any().any(), "missing values in patches.csv")
    for method in METHOD_COLORS:
        total = patches[[f"frac_{method}_{g}" for g in GROUPS]].sum(axis=1)
        check(np.allclose(total, 1), f"frac_{method}_* do not sum to 1")
    check(patches["split"].isin(SPLITS).all(), "patch without a valid split")


def check_tile(tile_id, meta, arrays):
    """Check that the arrays of one tile match its rows of patches.csv and are in range."""
    ids = meta["patch_id"].to_numpy(dtype=str)
    points, images = arrays["points"], arrays["images"]
    check(np.array_equal(arrays["point_ids"], ids) and np.array_equal(arrays["image_ids"], ids),
          f"{tile_id}: patch order of the arrays differs from patches.csv")
    check(list(arrays["feature_names"]) == config.POINT_FEATURES, f"{tile_id}: feature names")
    check(points.shape == (len(ids), config.N_POINTS, len(config.POINT_FEATURES))
          and points.dtype == np.float32, f"{tile_id}: points {points.shape} {points.dtype}")
    check(images.shape == (len(ids), config.IMAGE_SIZE, config.IMAGE_SIZE, 3)
          and images.dtype == np.uint8, f"{tile_id}: images {images.shape} {images.dtype}")
    check(not np.isnan(points).any(), f"{tile_id}: NaN in the points")
    x, y, z, intensity, return_number, n_returns = np.moveaxis(points, -1, 0)
    check(np.abs(x).max() <= 1 and np.abs(y).max() <= 1, f"{tile_id}: x / y outside [-1, 1]")
    check(z.min() >= 0, f"{tile_id}: negative z")
    check(intensity.min() >= 0 and intensity.max() <= 1, f"{tile_id}: intensity outside [0, 1]")
    check(((return_number >= 1) & (return_number <= n_returns)).all(),
          f"{tile_id}: return_number outside [1, number_of_returns]")


def check_tiles_and_collect(patches, example_ids, sample_ids):
    """Check every tile and keep the arrays the figures need, in one pass over the files.

    Returns (examples, feature_sample): examples maps each patch id of `example_ids`
    to its (points, image); feature_sample stacks the points of `sample_ids`.
    """
    examples, sample = {}, []
    for tile_id, meta in patches.groupby("tile_id", sort=False):
        arrays = load_tile(tile_id)
        check_tile(tile_id, meta, arrays)
        for k, patch_id in enumerate(meta["patch_id"]):
            if patch_id in example_ids:
                examples[patch_id] = (arrays["points"][k], arrays["images"][k])
        sample.append(arrays["points"][meta["patch_id"].isin(sample_ids).to_numpy()])
    return examples, np.concatenate(sample)


# --- Example selection -------------------------------------------------------

def random_examples(patches, n):
    """Return n random patches (fixed seed), each from a different tile."""
    one_per_tile = patches.groupby("tile_id").sample(1, random_state=config.SEED)
    return one_per_tile.sample(min(n, len(one_per_tile)), random_state=config.SEED)


def class_examples(patches):
    """Return one random patch per class group, among those where it has the largest top-view share.

    If a group is never the largest, the patch where its share is highest is used.
    """
    top = patches[[f"frac_top_{g}" for g in GROUPS]]
    dominant = top.to_numpy().argmax(axis=1)
    rows = []
    for k, group in enumerate(GROUPS):
        candidates, example = patches[dominant == k], group
        if candidates.empty:
            if top[f"frac_top_{group}"].max() == 0:
                print(f"No patch contains '{group}': no example")
                continue
            candidates = patches.loc[[top[f"frac_top_{group}"].idxmax()]]
            example = f"{group}, highest share"
        rows.append(candidates.sample(1, random_state=config.SEED).assign(example=example))
    return pd.concat(rows)


# --- Figures -----------------------------------------------------------------

def save(fig, name):
    """Save a figure to figures/<name> and close it."""
    path = config.FIGURES_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def patch_label(row, max_height):
    """Return a two-line title: example group, patch id, split, height range, main top-view shares."""
    shares = ", ".join(f"{g} {row[f'frac_top_{g}']:.0%}" for g in GROUPS
                       if row[f"frac_top_{g}"] >= 0.05)
    prefix = f"[{row['example']}] " if "example" in row else ""
    return (f"{prefix}{row['patch_id']} ({row['split']}), height 0-{max_height:.0f} m\n"
            f"top view: {shares}")


def plot_patch(fig, grid, slot, points, image, row):
    """Draw one patch in 3 panels of the figure grid: image, top view and 3D view of the points.

    The title is set on the image only and runs over the two point panels.
    """
    n_rows, n_cols = grid
    xyz = points[:, :3] * config.COORD_SCALE      # back to metres
    xyz = xyz[np.argsort(xyz[:, 2])]               # highest points drawn last (on top)
    height = dict(c=xyz[:, 2], cmap=HEIGHT_CMAP, s=3, linewidths=0)
    half = config.PATCH_SIZE / 2

    ax = fig.add_subplot(n_rows, n_cols, slot)
    ax.imshow(image)                               # row 0 = north, like the top view
    ax.set_title(patch_label(row, xyz[:, 2].max()), fontsize=8, loc="left")
    ax.axis("off")

    ax = fig.add_subplot(n_rows, n_cols, slot + 1)
    ax.scatter(xyz[:, 0], xyz[:, 1], **height)
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", xticks=[], yticks=[])

    ax = fig.add_subplot(n_rows, n_cols, slot + 2, projection="3d")
    ax.scatter(*xyz.T, **height)
    ax.set_box_aspect((1, 1, max(xyz[:, 2].max(), 10) / config.PATCH_SIZE))  # true scale
    ax.view_init(elev=30, azim=-60)
    ax.zaxis.set_major_locator(MaxNLocator(3))
    ax.tick_params(labelsize=6)
    ax.set_zlabel("m", fontsize=7)


def plot_examples(examples, rows, name, title):
    """Save the 3-panel view of every patch in `rows`, two patches per figure row."""
    n_rows = int(np.ceil(len(rows) / 2))
    fig = plt.figure(figsize=(17, 3.6 * n_rows))
    for k, (_, row) in enumerate(rows.iterrows()):
        points, image = examples[row["patch_id"]]
        plot_patch(fig, (n_rows, 6), 3 * k + 1, points, image, row)
    fig.suptitle(title)
    save(fig, name)


def plot_class_fractions(patches):
    """Save one histogram per class group, point-based and top-view fractions overlaid."""
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(18, 3.8), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, group in zip(axes, GROUPS):
        for method, color in METHOD_COLORS.items():
            values = patches[f"frac_{method}_{group}"]
            ax.hist(values, bins=bins, histtype="step", linewidth=2, color=color,
                    label=f"{METHOD_LABELS[method]} (mean {values.mean():.2f})")
        ax.set(yscale="log", title=group, xlabel="fraction of the patch")
        ax.legend(fontsize=7, loc="upper center")
    axes[0].set_ylabel("patches (log scale)")
    fig.suptitle(f"Class-group fractions, {len(patches)} patches")
    save(fig, "class_fractions.png")


def plot_fractions_by_split(patches):
    """Save the mean class-group fractions per split (point-based and top view)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    width = 0.8 / len(SPLITS)
    for ax, method in zip(axes, METHOD_COLORS):
        means = patches.groupby("split")[[f"frac_{method}_{g}" for g in GROUPS]].mean()
        for k, split in enumerate(SPLITS):
            if split not in means.index:  # e.g. a run on a single tile
                continue
            ax.bar(np.arange(len(GROUPS)) + (k - 1) * width, means.loc[split], width * 0.9,
                   color=config.SPLIT_COLORS[split], label=split)
        ax.set(xticks=range(len(GROUPS)), xticklabels=GROUPS, title=METHOD_LABELS[method])
    axes[0].set_ylabel("mean fraction")
    axes[0].legend()
    fig.suptitle("Mean class-group fractions per split")
    save(fig, "class_fractions_by_split.png")


def plot_split_counts(patches):
    """Save two bar charts: tiles and patches per split."""
    counts = {"tiles": patches.groupby("split")["tile_id"].nunique(),
              "patches": patches["split"].value_counts()}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, (what, values) in zip(axes, counts.items()):
        values = values.reindex(SPLITS).fillna(0).astype(int)
        bars = ax.bar(SPLITS, values, color=[config.SPLIT_COLORS[s] for s in SPLITS])
        ax.bar_label(bars, labels=[f"{v} ({v / values.sum():.0%})" for v in values], fontsize=8)
        ax.set(title=f"{what} per split", ylabel=what)
        ax.margins(y=0.15)
    save(fig, "split_counts.png")


def plot_point_features(sample):
    """Save one histogram per point feature (sample of patches, values as stored)."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for k, (ax, name) in enumerate(zip(axes.flat, config.POINT_FEATURES)):
        values = sample[:, :, k].ravel()
        if name in ("return_number", "number_of_returns"):
            bins = np.arange(0.5, values.max() + 1.5)
        else:
            bins = 50
        ax.hist(values, bins=bins, color=METHOD_COLORS["point"])
        ax.set(title=f"{name}: min {values.min():.2f}, max {values.max():.2f}")
        if name in ("x", "y"):   # ~uniform: linear scale
            ax.set_ylabel("points")
        else:                    # long tails: log scale
            ax.set(yscale="log", ylabel="points (log scale)")
    axes[0, 2].set_xlabel(f"z / {config.COORD_SCALE:.0f} m above the patch's lowest point")
    fig.suptitle(f"Point features as stored ({len(sample)} random patches x {config.N_POINTS} points)")
    fig.tight_layout()
    save(fig, "point_features.png")


def plot_points_per_patch(patches):
    """Save a histogram of the number of real points per patch (log scale)."""
    area = config.PATCH_SIZE ** 2
    median = patches["n_points"].median()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(patches["n_points"], bins=np.geomspace(config.N_POINTS, patches["n_points"].max(), 50),
            color=METHOD_COLORS["point"])
    ax.axvline(config.N_POINTS, color="#191919", linewidth=1, linestyle="--")
    ax.annotate(f"minimum kept: {config.N_POINTS}", (config.N_POINTS, 0.95),
                xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
                fontsize=8, va="top")
    ax.set(xscale="log", xlabel="real points in the patch (log scale)", ylabel="patches",
           title=f"Points per patch: median {median:.0f} ({median / area:.0f} points/m²)")
    save(fig, "points_per_patch.png")


# --- Main --------------------------------------------------------------------

def print_summary(patches, sample):
    """Print patches per split, dominant groups and the range of the height feature."""
    print(patches.groupby("split").agg(tiles=("tile_id", "nunique"),
                                       patches=("patch_id", "size"))
          .reindex(SPLITS, fill_value=0).to_string())
    top = patches[[f"frac_top_{g}" for g in GROUPS]].to_numpy()
    dominant = pd.Series(np.array(GROUPS)[top.argmax(axis=1)]).value_counts()
    print("Dominant group (top view):", dominant.to_dict())
    z = sample[:, :, 2]
    print(f"z (sample): max {z.max():.2f} = {z.max() * config.COORD_SCALE:.0f} m, "
          f"{(z > 1).mean():.2%} of points above 1 ({config.COORD_SCALE:.0f} m)")


def main():
    """Run the checks, print a summary and write the figures."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiles", nargs="+", help="only these tile ids (default: all)")
    args = parser.parse_args()

    patches = pd.read_csv(config.PATCHES_CSV)
    if args.tiles:
        patches = patches[patches["tile_id"].isin(args.tiles)].reset_index(drop=True)
    check_patch_table(patches)
    random_rows = random_examples(patches, N_EXAMPLES)
    class_rows = class_examples(patches)
    sample_ids = set(patches["patch_id"].sample(min(N_FEATURE_SAMPLE, len(patches)),
                                                random_state=config.SEED))
    example_ids = set(random_rows["patch_id"]) | set(class_rows["patch_id"])
    examples, sample = check_tiles_and_collect(patches, example_ids, sample_ids)
    print(f"All checks passed: {len(patches)} patches, {patches['tile_id'].nunique()} tiles")
    print_summary(patches, sample)

    plot_examples(examples, random_rows, "patch_examples_random.png",
                  "Random patches: image | points from above | 3D view (coloured by height)")
    plot_examples(examples, class_rows, "patch_examples_by_class.png",
                  "One patch per dominant class group (top view): image | points from above | 3D view")
    plot_class_fractions(patches)
    plot_fractions_by_split(patches)
    plot_split_counts(patches)
    plot_point_features(sample)
    plot_points_per_patch(patches)


if __name__ == "__main__":
    main()
