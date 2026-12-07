# LiDAR ↔ aerial imagery contrastive learning — preprocessing

Preprocessing pipeline for a CLIP-style model that aligns airborne LiDAR point
clouds (swisstopo **swissSURFACE3D**) with aerial orthophotos (swisstopo
**SWISSIMAGE**). Course project, Advanced Deep Learning, ZHAW.

## Setup

Requires [conda](https://docs.conda.io/). From the project root:

```powershell
conda create -n adl-lidar python=3.12 -y
conda activate adl-lidar
pip install -r requirements.txt
python preprocessing/00_check_env.py
```

The last command prints the OS, Python version, installed package versions and
whether an NVIDIA GPU is available. It exits with an error if a package is missing.

## Pipeline

Run the scripts in `preprocessing/` in order, from the project root
(with the `adl-lidar` environment active).

| Script | What it does |
|---|---|
| `00_check_env.py` | Checks OS, Python, required packages, LAZ support and GPU. |
| `01_select_tiles.py` | Selects the tiles and their LiDAR + orthophoto pair and writes `data/tiles.csv`. `--random`: the dataset, i.e. the test tile + random tiles of the 2024+ campaign, 50 in total (~3 min, metadata only). Without it: the tiles of `config.TILES` / `--tiles`; `--download` also downloads their raw files (to inspect a tile). |
| `02_inspect_tile.py` | Optional. Prints point count, density, attributes, class frequencies, returns, intensity and acquisition dates of the raw LiDAR file(s) of one tile, plus size, CRS and band statistics of its orthophoto (needs `01_select_tiles.py --download`). |
| `03_extract_patches.py` | For each tile of `data/tiles.csv`: downloads the raw files, cuts the tile into 50 x 50 m patches (1024 sampled points with 6 features, a 224 x 224 RGB image crop, class-group fractions), saves them and deletes the raw files (`--keep-raw` keeps them). Already saved tiles are skipped. About 1–2 min per tile (download ~35 s + extraction 30–75 s); ~48 MB of output per tile. |
| `04_split.py` | Geographic split: groups the tiles that are closer than 10 km to each other and assigns whole groups to test / val / train (~15 / 15 / 70 % of the tiles), so tiles of different splits are at least 10 km apart (checked by the script). Writes the `split` column to `tiles.csv` and `patches.csv` and saves `figures/split_map.png`. |
| `05_eda.py` | Sanity checks + EDA figures. Checks that arrays and `patches.csv` match (same patches, same order, shapes, dtypes) and that every value is in range; stops with an error if not. Then writes the figures listed below to `figures/` (~20 s). `--tiles` restricts it to some tiles (quick test). |
| `06_embed_images.py` | Precomputes the embedding of every image patch with the frozen ResNet-50 (ImageNet weights `IMAGENET1K_V2`, 2048-d vector after the global average pooling, not L2-normalised) and writes `data/image_embeddings.npz` (compressed, ~75 MB, versioned in git). Uses the GPU if available; ~20 min on CPU. `--tiles` + `--out` for a quick test. |

All parameters (paths, tiles, thresholds, patch settings) are set in
`preprocessing/config.py`. More steps are added as they are implemented.

Typical run (the versioned `data/tiles.csv` already holds the selected tiles and
their split, so the first two commands are only needed to redo the selection):

```powershell
python preprocessing/01_select_tiles.py --random
python preprocessing/04_split.py
python preprocessing/03_extract_patches.py
python preprocessing/05_eda.py
python preprocessing/06_embed_images.py
```

`04_split.py` only needs `tiles.csv`, so it can run before or after the extraction;
`03_extract_patches.py` copies the split into `patches.csv`. Re-running
`01_select_tiles.py` overwrites `tiles.csv`: run `04_split.py` again afterwards.

## Output

Written to `data/processed/` (DECISIONS.md D21):

```
data/processed/
├── patches.csv              # one row per patch, all tiles
└── tiles/
    ├── <tile>_points.npz    # points (P, 1024, 6) float32, patch_id, feature_names
    ├── <tile>_images.npz    # images (P, 224, 224, 3) uint8 RGB, patch_id
    └── <tile>_meta.csv      # rows of this tile (same order as the arrays)
```

`06_embed_images.py` writes `data/image_embeddings.npz`: `embeddings` (N, 2048) float32
and `patch_id`, in the same order as `patches.csv` (DECISIONS.md D29, D30). This file
is versioned, so the embeddings are available right after cloning the repository;
the patches themselves (`data/processed/`) are not and must be rebuilt with
`03_extract_patches.py`.

Point features: `x`, `y` (relative to the patch centre), `z` (relative to the
patch's lowest point), all divided by 25 m; `intensity` / 65535; `return_number`;
`number_of_returns`. `patches.csv` columns: `patch_id` (`<tile>_<column>_<row>`),
`tile_id`, `center_x`, `center_y` (LV95, m), `n_points`, `lidar_year`,
`image_year`, `year_gap`, the class-group fractions `frac_point_*`
(share of points) and `frac_top_*` (share of 1 m cells, by the highest point) for
`ground`, `vegetation`, `building`, `water`, `other`, and `split`
(`train` / `val` / `test`).

```python
import numpy as np, pandas as pd
patches = pd.read_csv("data/processed/patches.csv")
with np.load("data/processed/tiles/2697-1261_points.npz") as f:
    points, patch_id = f["points"], f["patch_id"]   # rows match patches.csv
```

### Dataset summary and figures

19,634 patches from 50 tiles: train 12,440 (32 tiles), val 3,998 (10), test 3,196 (8).
Tiles of different splits are at least 10 km apart (closest pair: 10.2 km, D28).
Figures written by `05_eda.py` to `figures/`:

| Figure | Content |
|---|---|
| `split_map.png` | Tiles on the LV95 grid, coloured by split (from `04_split.py`) |
| `split_counts.png` | Tiles and patches per split |
| `patch_examples_random.png` | 8 random patches: image, points from above, 3D view (coloured by height) |
| `patch_examples_by_class.png` | One patch per dominant class group (top view) |
| `class_fractions.png` | Distribution of every class-group fraction, point-based vs top view |
| `class_fractions_by_split.png` | Mean class-group fractions per split |
| `point_features.png` | Distribution of the 6 stored point features (2000 random patches) |
| `points_per_patch.png` | Number of real points per patch (median ~30 points/m²) |

Things to know before training (DECISIONS.md D25-D28):
- Classes are imbalanced: on average ~57 % ground, ~35 % vegetation, ~4 % building,
  ~4 % other and <1 % water (top view). Water is rare (lake patches have too few
  real points and were mostly dropped): only 58 patches are more than 50 % water,
  52 in train, 5 in val and 1 in test, so it should be merged into "other" in the
  linear probe.
- The splits differ in composition: the mean share of buildings (top view) is
  3.6 % in train, 8.2 % in val and 2.6 % in test (`class_fractions_by_split.png`).
- `z` mixes terrain slope and object height: it reaches ~9.5 (238 m) in the
  mountains and ~21 % of the points are above 1. Rescale it on load (e.g. subtract
  the patch mean) when training.
- `return_number` and `number_of_returns` are stored as raw integers (up to ~15).

## Data sources

Both products come from the Federal Office of Topography **swisstopo** and are
downloaded from the public STAC API `https://data.geo.admin.ch/api/stac/v1`
(no API key needed).

| Product | STAC collection | Format |
|---|---|---|
| swissSURFACE3D (classified LiDAR point cloud) | `ch.swisstopo.swisssurface3d` | `.las.zip` (campaigns up to 2023), COPC `.copc.laz` (from 2024); ~160–190 MB per tile |
| SWISSIMAGE 10 cm (RGB orthophoto) | `ch.swisstopo.swissimage-dop10` | Cloud-optimised GeoTIFF, 10000 x 10000 px, ~60 MB per tile (some 2026 files: 4 bands R, G, B + near infrared, ~380 MB; only RGB is used) |

Both use the same 1 km x 1 km tile grid in LV95 (EPSG:2056). A tile id `EEEE-NNNN`
is the km coordinate of the tile's south-west corner (e.g. `2697-1261`).
Each tile has several acquisition years (only the year is published). We use only
the new LiDAR campaign (2024 on, COPC) paired with the closest orthophoto year,
and only if the two years are at most 1 year apart; other tiles are skipped
(rules in [DECISIONS.md](DECISIONS.md), D7 and D11, thresholds in `config.py`).

`data/tiles.csv` lists the exact files used, so the dataset can be rebuilt from
the public source at any time. Raw data is never versioned or shared.

### LiDAR classes (campaign 2024 onwards)

Official classification of swissSURFACE3D from 2024 on, as published on the
[swisstopo product page](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d)
(section "Technical details"):

| Code | Object type | ASPRS class name |
|---|---|---|
| 1 | Unclassified and temporary objects | Unclassified |
| 2 | Ground | Ground |
| 3 | Vegetation (low, medium, high) | Low Vegetation |
| 6 | Building roofs | Building |
| 9 | Water | Water |
| 14 | High-voltage / power line | Wire – Conductor (Phase) |
| 15 | Masts with a load-bearing function | Transmission Tower |
| 17 | Bridge, overpass, viaduct and footbridge deck | Bridge Deck |
| 26 | Building facades | Reserved |
| 27 | Bridge piers and viaduct stay cables | Reserved |

The 2024+ files also contain synthetic points (flag `synthetic`, class 2,
`return_number` 0) that swisstopo adds on water bodies and under bridges; they are
not real measurements.

## Project structure

```
ADL-Project/
├── README.md            # this file
├── DECISIONS.md         # log of all design decisions (what / why / date)
├── requirements.txt     # pinned Python dependencies
├── preprocessing/       # one numbered script per pipeline step
│   ├── config.py        # all paths and parameters
│   └── common.py        # shared helpers (tile geometry, STAC queries, download, output paths)
├── data/                # raw/ and processed/ data (not versioned), tiles.csv and image_embeddings.npz (versioned)
└── figures/             # sanity-check and EDA figures
```

All design decisions and their reasons are logged in [DECISIONS.md](DECISIONS.md).
