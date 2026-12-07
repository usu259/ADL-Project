# Decision log

Every design decision taken for the project: what, why, and when.
Newest entries at the bottom.

## D1 — Code structure (2026-12-06, step 1)
**Decision:** One numbered script per pipeline step in `preprocessing/`, run in order
(`00_check_env.py`, `01_download.py`, ...). All parameters live in a single
`preprocessing/config.py`; small shared helpers live in `preprocessing/common.py`.
**Why:** Simple, the execution order is obvious, easy to read and grade.
Alternatives rejected: an installable package (too much boilerplate for a 5-step
pipeline) and notebooks (hidden state, hard to reproduce and grade).

## D2 — Python environment (2026-12-06, step 1)
**Decision:** Dedicated conda environment `adl-lidar` with Python 3.12; packages
installed with `pip install -r requirements.txt`.
**Why:** Reproducible, the teammate can recreate exactly the same environment.
Using `base` was rejected because it contains hundreds of unrelated packages, so
`requirements.txt` would never really be validated.

## D3 — Dependencies (2026-12-06, step 1)
**Decision:** Minimal `requirements.txt`: `laspy[lazrs]`, `rasterio`, `numpy`,
`pandas`, `matplotlib`, `requests`, `tqdm`. Packages are added only when a step
needs them. Exact versions are pinned once the environment works.
No `geopandas` (tile IDs already carry the LV95 coordinates) and no
`pystac-client` (the swisstopo STAC API is plain JSON, `requests` is enough) for now.
`torch` / `torchvision` are added only at step 9 (image embeddings).
**Why:** Fewer dependencies mean a faster setup and fewer install problems on
Windows; pinned versions make the results reproducible.

## D4 — Version control (2026-12-06, step 1)
**Decision:** Git repository in the project folder; `data/` is excluded via `.gitignore`.
**Why:** Two people work on the code; the data files are too large to version.

## D5 — No alignment check (2026-12-06, step 4)
**Decision:** Step 4 (LiDAR / orthophoto alignment check) is skipped; both products
are assumed to be aligned on the same LV95 grid.
**Why:** Given in the project plan.

## D6 — Raw data handling: download, process, delete (2026-12-06, step 2)
**Decision:** Raw tiles are downloaded one tile pair at a time (full LiDAR file +
full orthophoto), the patches are extracted, then the raw files are deleted
(an option keeps them for inspection and debugging). Raw data is never shared:
the teammate gets the code (git), the tile list (`tiles.csv`) and the processed
dataset only.
**Why:** At most ~0.5 GB of raw data on disk at any time, and it works for every
acquisition year and file format (`.las.zip` up to 2023, COPC from 2024).
Rejected: reading only the needed windows remotely (COG / COPC). It works only for
LiDAR from 2024 on (restricting the study area), depends on the network during
processing, needs more code, and for full-tile patch extraction it downloads
almost the whole file anyway.

## D7 — Pairing of acquisition years (2026-12-06, step 2)
**Decision:** Each tile has 1–2 LiDAR campaigns and 2–3 orthophoto years (only the
year is published, no exact date). Per tile we use the (LiDAR year, image year)
pair with the smallest gap; on ties, the most recent pair. Both years and the gap
are stored in the metadata.
**Why:** Minimises the temporal mismatch (the gap is almost always 1 year).
Rejected: always the newest LiDAR (gap sometimes 2 years) and all pairs (the same
places twice, double download). A filter on the gap can be added later, once its
distribution is known.

## D8 — Orthophoto resolution (2026-12-06, step 2)
**Decision:** SWISSIMAGE 10 cm (`gsd = 0.1 m`): a 50 m patch is 500 x 500 px,
then resized to 224 x 224.
**Why:** The 2 m product gives only 25 x 25 px per patch, far too little detail.

## D9 — Test tile (2026-12-06, step 2)
**Decision:** Tile `2697-1261` (Winterthur). For step 3 we download both LiDAR
campaigns (2018 `.las.zip` and 2024 COPC) plus the paired 2025 orthophoto (~420 MB)
and keep them on disk.
**Why:** Lets us check at once whether the two LiDAR campaigns differ in file
format, attributes, class codes or point density.

## D10 — Reading the `.las.zip` files (2026-12-06, step 3)
**Decision:** LiDAR campaigns up to 2023 come as a zip holding one uncompressed
`.las` (417 MB for the test tile). laspy reads it directly from the zip, in memory;
nothing is extracted to disk.
**Why:** No extra disk space and one line of code, in line with D6. Tested: 14.9 M
points read in 1.7 s, as fast as the COPC file (33 M points in 2.1 s).
Rejected: extracting to disk (+417 MB per tile, extra clean-up, no speed gain) and
converting to LAZ at download time (more time and code).
After D11 this is only needed to inspect old-campaign files (step 3 comparison).

## D11 — Only the new LiDAR campaign (2024+), year gap at most 1 (2026-12-06, step 3)
**Decision:** Only tiles of the new swissSURFACE3D campaign are used (LiDAR year
>= 2024, COPC format). Each is paired with the closest orthophoto year (rule D7)
and kept only if the gap is at most 1 year; other tiles are skipped. For now this
limits the study area to north-eastern Switzerland (cantons ZH, SH, TG, SG, AR,
AI, GL, SZ, ZG, the part already surveyed in the new campaign).
*Correction (step 7):* listing the whole campaign showed a wider coverage: 15'783
tiles, i.e. north-eastern Switzerland (2024), Aargau / western Zurich (2026) and
most of western Switzerland (Vaud, Geneva, Fribourg; 2024–2025).
**Why:** Step 3 showed that the two campaigns differ a lot: raw vs normalised
intensity (median 125 vs 36'348), new classes in 2024 (codes 14, 15, 26, 27),
density 15 vs 33 pts/m2, `.las.zip` vs COPC. One campaign gives a homogeneous
dataset and a simpler pipeline (no class unification or intensity normalisation
across campaigns). A metadata survey of 102 tiles on a 20 km grid over
Switzerland gave a gap of 1 year for 92 % of the tiles, 0 years for 4 % and 2 years
for 4 %; in the new campaign 29 of 40 sampled tiles have a gap of at most 1 year.
Rejected: all of Switzerland (mixes the two campaigns) and only same-year tiles
(about 4 % of the tiles, scattered, and LiDAR and images come from different
seasons anyway: LiDAR is flown leaf-off, e.g. 14 Feb 2024 for the test tile).

## Step 5 — patch extraction (2026-12-06)
Measured on the test tile (50 m patches, real points only): 32k–209k points per
patch (median 76k); random sampling of 1024 points takes 1.5 ms per patch, farthest
point sampling (FPS) 6.1 s on all points or 0.52 s on a random pre-sample of 8192.

### D12 — Patch size: 50 x 50 m
**Why:** The original plan. 400 patches per tile; the 500 x 500 px image window is
resized to 224 x 224 (0.22 m/px). Rejected: 25–32 m (less context, more extreme
class fractions) and 100 m (only 100 patches per tile, 0.45 m/px, very mixed patches).

### D13 — Patch positions: fixed, non-overlapping 20 x 20 grid aligned with the tile
**Why:** Patches never cross tile borders, no near-duplicates, simplest code.
Augmentation (rotations, jitter) is done at training time. Rejected: random offsets
or several crops per tile and a 25 m sliding window (overlapping patches act as
near-duplicate negatives in a contrastive batch, and need more storage).

### D14 — 1024 points per patch
**Why:** The original plan and the PointNet standard (~1.3 % of the real points of a
median patch, about 1 point per 2.4 m2). Rejected: 2048 / 4096 (2–4x memory and
training cost).

### D15 — Sampling: random, without replacement
**Why:** Instant (1.5 ms per patch) and simplest. Known limitation: it follows the
point density, so dense areas (multi-return vegetation, overlapping flight strips)
are over-represented. Rejected: 1 m voxel grid + random (more uniform, one more
parameter) and FPS (~0.5 s per patch even on a pre-sample, ~3 h for 50 tiles).

### D16 — Coordinate normalisation: fixed metric scale
**Decision:** x, y relative to the patch centre, z relative to the lowest point of
the patch, all three divided by 25 m (half the patch size): x, y lie in [-1, 1].
**Why:** Heights stay comparable across patches (a 30 m building stays taller than a
10 m one). Rejected: per-patch unit-sphere normalisation (PointNet default), which
loses the real scale.

### D17 — Point features stored
**Decision:** Per point: normalised x, y, z, intensity / 65535, return_number,
number_of_returns (float32, ~24 KB per patch). Which ones the model uses is decided
at training time, without re-running the preprocessing. The class code is never
stored as an input feature: the class fractions are the linear-probe target.
**Why:** Flexibility at almost no cost. Rejected: xyz only, xyz + intensity.

### D18 — Class groups for the label fractions
**Decision:** 5 groups: ground (2), vegetation (3), building (6 roofs + 26 facades),
water (9), other (every other code: 1, 14, 15, 17, 27).
**Why:** The rare codes (15, 17, 27) are almost always ~0 and would give noisy
targets. Water is absent in the test tile but common in north-eastern Switzerland
(lakes, rivers). Rejected: all 10 codes separately, 4 groups with water in "other".

### D19 — Fraction computation: both point-based and top-view
**Decision:** Computed on all real points of the patch (not on the 1024 sampled):
(a) point-based: share of points per group; (b) top-view: share of occupied 1 x 1 m
cells per group, each cell taking the class of its highest point. Both are stored;
the one used in the evaluation is chosen later.
**Why:** Point-based is the literal class composition but weights vegetation and
facades more (more points); top-view matches what the image sees. On the test tile
they differ by 3–8 percentage points. Storing both costs ~10 lines and no run time.

### D20 — Filters and image crop
**Decision:** Synthetic points are removed. A patch is skipped if it has fewer than
1024 real points or if more than 1 % of its image pixels are pure black or pure
white (no-data). The image window (500 x 500 px at 0.1 m) is read and averaged down
to 224 x 224 RGB uint8 by rasterio, north up, same orientation as the point x / y.
A fixed seed (per tile) makes the sampling reproducible.
**Why:** Synthetic points are not measurements; sampling needs at least 1024 points;
no-data pixels would give wrong image/point pairs. Rejected: sampling with
replacement for patches with few points.

## D21 — Output format: one npz per tile and modality + CSV metadata (2026-12-06, step 6)
**Decision:** In `data/processed/tiles/`, per tile:
`<tile>_points.npz` (points (P, 1024, 6) float32, `patch_id`, `feature_names`),
`<tile>_images.npz` (images (P, 224, 224, 3) uint8 RGB, `patch_id`), both
compressed, and `<tile>_meta.csv` (one row per patch). `data/processed/patches.csv`
concatenates all per-tile tables; its rows follow the array order. Columns:
`patch_id` (`<tile>_<column>_<row>`), `tile_id`, `center_x`, `center_y` (LV95),
`n_points` (real points), `lidar_year`, `image_year`, `year_gap`, 5 `frac_point_*`
and 5 `frac_top_*` fractions; `split` is added in step 7. The metadata CSV of a tile
is written last, so its presence marks a complete tile and re-runs skip it.
Implementation of D6: `03_extract_patches.py` downloads, extracts, saves and then
deletes the raw files tile by tile (`--keep-raw` keeps them). Because of that,
`01_download.py` became `01_select_tiles.py`: by default it only writes
`data/tiles.csv`; `--download` fetches the raw files (to inspect a tile, step 3).
**Why:** Lossless, no new dependency, one tile = one resumable unit, and the two
modalities are separate, so points + CSV (~5 MB per tile) can be shared without the
images (~45 MB per tile). Measured on the test tile: 0.7 s to load a tile, ~7 s to
write it. Rejected: one JPEG per patch (images 5x smaller but lossy, ~20'000 small
files, needs pillow) and a single HDF5 file (new dependency, can be corrupted if
interrupted, harder to resume).

## D22 — Tile selection: 50 random tiles from the whole 2024+ campaign (2026-12-06, step 7)
**Decision:** The candidates are all tiles with LiDAR from 2024 on (15'783 tiles:
north-east, Aargau / western Zurich, western Switzerland). They are shuffled with
the fixed seed and the first ones with a valid pair (D11) are kept until there are
50, the Winterthur test tile included (~20'000 patches, ~1.5 h of processing,
~2.4 GB of output). `data/tiles.csv` (versioned) is the reference list: re-running
the random selection later could differ if swisstopo publishes new tiles.
**Why:** Largest landscape variety (cities, farmland, forests, lakes, Jura, Prealps
and Alps), objective and reproducible; the land-cover mix follows reality (few
urban tiles). 50 tiles is in the 10k–40k pair range we aimed at and keeps CPU
training manageable. Rejected: only the north-eastern 2024 block (less variety),
hand-picked landscape blocks (subjective, few areas per split), 25 or 100 tiles.

## D23 — Geographic split: 10 x 10 km blocks, 70 / 15 / 15 (2026-12-06, step 7)
**Updated by D28 (2026-12-07):** the 10 km blocks were replaced by distance groups;
the 15 / 15 / 70 targets and the random assignment of whole groups still hold.
**Decision:** Tiles are grouped in 10 x 10 km blocks; whole blocks are assigned at
random (fixed seed) to test, then val, until each holds round(15 %) of the tiles;
the remaining blocks go to train (~70 %). Patches inherit the split of their tile.
**Why:** No patch of the same area can be in two splits, and nearby tiles (same
block) always share a split, so there is no spatial leakage. Validation is needed
for early stopping and hyper-parameters; ~3'000 test patches give a stable
Recall@k. Rejected: split by single tile (neighbouring tiles could land in
different splits), by region (useful later as an extra out-of-region experiment,
not as the main split), 80 / 10 / 10 (smaller test set).

## D24 — Sanity checks and EDA figures (2026-12-06, step 8)
**Decision:** One script, `preprocessing/05_eda.py`, reads `data/processed/`, runs
automatic checks (stops with an error if one fails) and writes PNG figures
(150 dpi) to `figures/`.
- Checks: per tile, the npz arrays and the meta CSV have the same rows in the same
  `patch_id` order; no NaN; x, y in [-1, 1], z >= 0, intensity in [0, 1],
  1 <= return_number <= number_of_returns; class fractions sum to 1; every patch
  has a split.
- Patch examples: image | top view of the points coloured by height | oblique 3D
  view; 8 random patches (fixed seed, different tiles) and one patch per dominant
  class group (the point cloud has no per-point class, D17, so it is coloured by
  height).
- Class fractions: one histogram per group with point-based and top-view
  fractions overlaid, plus the mean fraction per split.
- Patches and tiles per split (bar chart).
- Extra: histograms of the 6 point features (sample of ~2000 patches) and of the
  number of real points per patch.
**Why:** Reproducible with one command and no new dependency (a notebook would
need jupyter). The checks catch format errors before training; the figures show
class imbalance, split balance and the scale of the normalised features.
Rejected: Jupyter notebook, top-view only examples, boxplots per split (hide the
many zeros of the distributions).

## D25 — Orthophotos: read only the RGB bands (2026-12-06, step 8)
**Decision:** `image_crop` reads bands 1-3 (red, green, blue) only. The two tiles
whose 2026 orthophoto has a 4th band (near infrared: 2520-1153 and 2498-1116, both
train) were deleted from `data/processed/` and extracted again with the fixed code
(~1 GB download, 3 min); all 50 tiles now pass the checks of `05_eda.py`.
**Why:** The 2026 SWISSIMAGE files are R, G, B + NIR; the old code read every band
and stored (224, 224, 4) crops, which a pretrained ResNet-50 cannot use. Found by
the shape check of step 8. Re-extracting (instead of dropping the 4th band from the
saved files by hand) keeps every output file produced by the final code.

## D26 — Water stays a rare class, no new extraction (2026-12-06, step 8)
**Decision:** Accept the water imbalance: only 58 patches are more than 50 %
water (top view), 1 in train, 26 in val, 31 in test. In the linear probe, water
will be merged into "other" (or reported as not learnable); the retrieval
evaluation is not affected.
**Why:** On water the laser returns few real points, so most lake patches were
dropped by the 1024-point rule (D20), e.g. 249 patches of tile 2510-1165 (train).
Recovering them would mean re-running 6 tiles with a lower threshold (~3 GB) for
patches with very few points, i.e. poor LiDAR/image pairs. Rejected: lowering the
threshold, adding lake tiles to train (new selection + changing the split logic).
**Update 2026-12-07 (new split, D28):** the 58 water-dominated patches are now 52 in
train, 5 in val and 1 in test. Water is still too rare to be evaluated on its own,
so merging it into "other" in the linear probe still applies.

## D27 — z scaling is decided at training time (2026-12-06, step 8)
**Decision:** Keep the stored z (height above the patch's lowest point / 25 m,
D16); how to rescale it (e.g. subtract the patch mean, larger divisor) is chosen
when training the PointNet, as a transform applied on load.
**Why:** On slopes and in the mountains z mixes terrain slope and object height:
up to 9.5 (238 m) and ~21 % of the points above 1. Any linear rescaling can be done
on load without re-extracting. Rejected: height above ground from a local terrain
model (separates objects from terrain but needs a new extraction of all 50 tiles,
~12.5 GB, and more code; it also drops the terrain shape).

## D28 — Split by distance groups: at least 10 km between splits (2026-12-07, step 7)
**Decision:** The 10 x 10 km blocks of D23 are replaced by distance groups: tiles
closer than 10 km to each other (centre to centre), directly or through a chain of
other tiles, form a group (32 groups, the largest has 5 tiles). Whole groups are
assigned at random (fixed seed) to test, then val, as in D23: a group is added
while the split is still below its target of 8 tiles, so the last group can exceed
it. Result: train 32 / val 10 / test 8 tiles = 12,440 / 3,998 / 3,196 patches
(63 / 20 / 16 %). `04_split.py` computes the smallest distance between tiles of
different splits, prints it, writes it on the split map and stops with an error if
it is below 10 km. It is now 10.2 km (before: 4.5 km, 5 pairs below 10 km).
**Why:** The blocks did not guarantee any distance: 33 of the 41 blocks held a
single tile, so the split was almost a random split by tile, and two tiles on the
two sides of a block border could have been neighbours in different splits. With
the groups a minimum distance holds by construction. Only the `split` column of
`tiles.csv` / `patches.csv` changed: nothing was downloaded or extracted again.
10 km is the largest practical threshold (at 15 km one group has 17 tiles, at
20 km 33). Rejected: keeping the blocks and only reporting the measured distance
(no guarantee); a whole region (western Switzerland) as test set (see D23);
skipping a group that would exceed the target (34 / 8 / 8 tiles; we kept the
assignment rule of D23).
**Limits:** Tiles of different splits still come from the same regions and flight
campaigns, so the test set measures generalisation to new areas, not to new
regions. The splits differ in composition (top view, mean share of buildings:
train 3.6 %, val 8.2 %, test 2.6 %; only 7 test patches are more than 50 % building).

## D29 — Image embeddings: frozen ResNet-50, computed once (2026-12-07, step 9)
**Updated by D30 (2026-12-07):** the file is now `data/image_embeddings.npz`,
compressed (~75 MB); its content is unchanged.
**Decision:** `06_embed_images.py` passes every 224 x 224 RGB crop (scaled to
[0, 1], ImageNet mean / std) through torchvision's ResNet-50 with the
`IMAGENET1K_V2` weights and without its classification layer. The embedding is the
2048-d vector after the global average pooling, stored as float32 and not
L2-normalised. All patches go to one file, `data/processed/image_embeddings.npz`
(`embeddings` (N, 2048), `patch_id`, same order as `patches.csv`; ~160 MB). The
script checks that the images of each tile match `patches.csv`. Computed on the
local CPU (~20 min); the script uses a GPU if there is one. New dependencies:
`torch`, `torchvision`.
**Why:** The image branch is frozen, so its output never changes: computing it once
makes training much faster and the training code does not need the images. V2 are
the most recent torchvision weights (80.9 % vs 76.1 % ImageNet top-1). Normalising
and projecting are left to the training code. One file is the simplest to load.
Rejected: `IMAGENET1K_V1` weights (only useful to compare with older papers); one
file per tile (50 files to concatenate at training time).
**Check (tile 2697-1261):** 400 distinct embeddings, no NaN; for 64 % of the
patches the nearest neighbour has the same dominant class group (33 % for random
pairs).

## D30 — Image embeddings versioned in git, compressed (2026-12-07, step 9)
**Decision:** `06_embed_images.py` writes the embeddings to `data/image_embeddings.npz`
with `np.savez_compressed`, and `.gitignore` lets this one file through, so it is
versioned and pushed to GitHub with the code. The content is the same as in D29
(`embeddings` (19634, 2048) float32, `patch_id`): the compression is lossless
(checked: bit-identical arrays) and the file is read with the same `np.load`.
**Why:** The embeddings are needed to train the point branch, and versioning them
spares everyone who clones the repository the ~20 min ResNet-50 run. Uncompressed
the file is 154.5 MiB, above GitHub's limit of 100 MiB per file; compressed it is
75.0 MiB (many values are close to zero). It sits in `data/` next to `tiles.csv`
because `data/processed/` stays out of git. Rejected: float16 (42.7 MiB, but no
longer identical to the script output), Git LFS (extra tool for every user), not
versioning the file (to be handed over separately).
