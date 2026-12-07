"""Step 9: precompute the frozen ResNet-50 embedding of every image patch.

The image branch of the model is a frozen ResNet-50 pretrained on ImageNet, so
its output never changes: it is computed once here and reused at training time.

For every patch of data/processed/patches.csv the 224 x 224 RGB crop is scaled
to [0, 1], normalised with the ImageNet mean / std and passed through ResNet-50
without its classification layer. The embedding is the 2048-d vector after the
global average pooling (not L2-normalised).

Output: data/image_embeddings.npz (compressed, ~75 MB, versioned in git: D30)
    embeddings (N, 2048) float32, patch_id (N,) -- same order as patches.csv

Uses the GPU if one is available, otherwise the CPU.

Usage (from the project root, after 03_extract_patches.py):
    python preprocessing/06_embed_images.py
    python preprocessing/06_embed_images.py --tiles 2697-1261 --out test.npz   # quick test
"""

import argparse

import numpy as np
import pandas as pd
import torch
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm

import config
from common import tile_output_paths

BATCH_SIZE = 128
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_model(device):
    """Return the pretrained ResNet-50 without its classification layer, in eval mode."""
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()  # output = 2048-d vector after global average pooling
    return model.eval().to(device)


def preprocess(images, device):
    """Turn a (B, H, W, 3) uint8 array into a normalised (B, 3, H, W) float tensor."""
    batch = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (batch - mean) / std


@torch.no_grad()
def embed_images(model, images, device):
    """Return the (P, 2048) float32 embeddings of a (P, H, W, 3) uint8 image array."""
    outputs = [model(preprocess(images[start:start + BATCH_SIZE], device)).cpu().numpy()
               for start in range(0, len(images), BATCH_SIZE)]
    return np.concatenate(outputs).astype(np.float32)


def embed_tile(model, tile_id, patch_ids, device):
    """Embed the images of one tile, checking that they match `patch_ids` (patches.csv order)."""
    with np.load(tile_output_paths(tile_id)[1]) as f:
        images, stored_ids = f["images"], f["patch_id"]
    if list(stored_ids) != list(patch_ids):
        raise ValueError(f"{tile_id}: images and patches.csv do not hold the same patches")
    return embed_images(model, images, device)


def main():
    """Embed every patch of patches.csv (or of --tiles) and save one npz file."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiles", nargs="+", help="tile ids to embed (default: all)")
    parser.add_argument("--out", default=config.IMAGE_EMBEDDINGS, help="output file")
    args = parser.parse_args()

    patches = pd.read_csv(config.PATCHES_CSV)
    if args.tiles:
        patches = patches[patches["tile_id"].isin(args.tiles)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    print(f"Embedding {len(patches)} patches on {device}")

    groups = patches.groupby("tile_id", sort=False)["patch_id"]
    embeddings = np.concatenate([embed_tile(model, tile_id, ids, device)
                                 for tile_id, ids in tqdm(groups)])
    # compressed: lossless and small enough (< 100 MB) to be versioned on GitHub (D30)
    np.savez_compressed(args.out, embeddings=embeddings,
                        patch_id=patches["patch_id"].to_numpy(dtype=str))
    print(f"Wrote {args.out}: embeddings {embeddings.shape}")

if __name__ == "__main__":
    main()
