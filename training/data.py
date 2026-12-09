"""Data loading for the training phase.

Reads the output of the preprocessing (DECISIONS.md D21, D30):
    data/processed/patches.csv               one row per patch
    data/processed/tiles/<tile>_points.npz   points (P, 1024, 6) float32
    data/image_embeddings.npz                ResNet-50 embeddings (N, 2048) float32
and gives, for one split, three aligned tensors: the points (model input), the image
embeddings (contrastive target) and the linear-probe target chosen by config.TARGET:
the class fractions, or the forest type read from data/forest_mix.csv (D40).

Quick check, from the project root:  python training/data.py
"""

import math

import numpy as np
import pandas as pd
import torch

import config


def load_points(patches):
    """Return the model input (N, 1024, F) of the patches of the table (D33).

    z is centred on the patch median (config.CENTER_Z), then the features of
    config.POINT_FEATURES are selected.
    """
    arrays = []
    for tile_id, ids in patches.groupby("tile_id", sort=False)["patch_id"]:
        with np.load(config.PATCH_TILES_DIR / f"{tile_id}_points.npz") as f:
            assert list(f["patch_id"]) == list(ids), f"{tile_id}: points and patches.csv differ"
            arrays.append(f["points"])
            names = list(f["feature_names"])
    points = np.concatenate(arrays)
    if config.CENTER_Z:
        z = names.index("z")
        points[..., z] -= np.median(points[..., z], axis=1, keepdims=True)
    return points[..., [names.index(name) for name in config.POINT_FEATURES]]


def load_image_embeddings(patches):
    """Return the (N, 2048) image embeddings of the patches, matched by patch id."""
    with np.load(config.IMAGE_EMBEDDINGS) as f:
        row_of = pd.Series(np.arange(len(f["patch_id"])), index=f["patch_id"])
        return f["embeddings"][row_of[patches["patch_id"]].to_numpy()]


def class_fractions(patches):
    """Return the (N, 4) class fractions of the groups of config.FRACTION_GROUPS.

    "other" is what is left after the named groups, so every row sums to 1.
    """
    named = [group for group in config.FRACTION_GROUPS if group != "other"]
    fractions = patches[[f"frac_{config.FRACTION_KIND}_{group}" for group in named]].to_numpy(np.float32)
    other = np.clip(1 - fractions.sum(axis=1, keepdims=True), 0, 1)
    return np.concatenate([fractions, other], axis=1)


def forest_fractions(patches):
    """Return the (N, 2) shares of deciduous and coniferous trees of the patches (D40).

    The rows of the patches that are not forest (fewer than config.FOREST_MIN_CELLS
    forest cells out of 25) are NaN: these patches have no target.
    """
    forest = pd.read_csv(config.FOREST_MIX_CSV).set_index("patch_id").loc[patches["patch_id"]]
    is_forest = forest["forest_cells"] >= config.FOREST_MIN_CELLS
    deciduous = forest["deciduous"].where(is_forest).to_numpy(np.float32)
    return np.stack([deciduous, 1 - deciduous], axis=1)


def load_split(split):
    """Return (points, image embeddings, target) of "train", "val" or "test".

    Three tensors with one row per patch, in the same order. The target is the one of
    config.TARGET; its rows are NaN for the patches that do not have it.
    """
    patches = pd.read_csv(config.PATCHES_CSV)
    patches = patches[patches["split"] == split]
    target = forest_fractions(patches) if config.TARGET == "forest" else class_fractions(patches)
    arrays = load_points(patches), load_image_embeddings(patches), target
    return tuple(torch.from_numpy(array) for array in arrays)


def load_target_split(split):
    """Return load_split(split) restricted to the patches that have the target.

    Used by the supervised reference and by the linear probe: all the patches for the
    target "classes", only the forest patches for "forest".
    """
    points, image_embeddings, target = load_split(split)
    has_target = ~target.isnan().any(dim=1)
    return points[has_target], image_embeddings[has_target], target[has_target]


def augment_points(points):
    """Random rotation around the vertical axis and small jitter of x, y, z (D35).

    points: (B, N, F) tensor. Every patch gets its own angle; the other features are
    unchanged. Used in training only.
    """
    ix, iy, iz = (config.POINT_FEATURES.index(axis) for axis in "xyz")
    angle = torch.rand(len(points), 1, device=points.device) * 2 * math.pi
    cos, sin = torch.cos(angle), torch.sin(angle)
    x, y = points[..., ix], points[..., iy]
    rotated = points.clone()
    rotated[..., ix] = cos * x - sin * y
    rotated[..., iy] = sin * x + cos * y
    rotated[..., [ix, iy, iz]] += torch.randn(*points.shape[:2], 3, device=points.device) * config.JITTER_STD
    return rotated


def label_draws():
    """Return the (share of labels, seed) pairs used by the linear probe and by the
    supervised reference (D37): LABEL_DRAWS seeds for every share below 1, one for 1."""
    return [(fraction, seed) for fraction in config.LABEL_FRACTIONS
            for seed in range(config.LABEL_DRAWS if fraction < 1 else 1)]


def labelled_subset(n_patches, fraction, seed):
    """Return the indices of the training patches whose labels may be used (D37).

    A random share `fraction` of the n_patches, fixed by `seed`, so that the linear
    probe and the supervised reference use exactly the same labelled patches.
    """
    if fraction >= 1:
        return torch.arange(n_patches)
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(n_patches, generator=generator)[:max(1, round(fraction * n_patches))]


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        points, image_embeddings, target = load_split(split)
        has_target = ~target.isnan().any(dim=1)
        print(f"{split}: points {tuple(points.shape)}, image embeddings {tuple(image_embeddings.shape)}, "
              f"{int(has_target.sum())} patches with the target \"{config.TARGET}\", "
              f"mean {[round(v, 3) for v in target[has_target].mean(dim=0).tolist()]}")
