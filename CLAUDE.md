# Context
I'm working on a university project (Advanced Deep Learning, ZHAW, deadline 14.12.2026) with a teammate.
Project: CLIP-style contrastive learning between airborne LiDAR and aerial imagery.
- LiDAR: swisstopo swissSURFACE3D (classified point clouds, LAZ, 1 km tiles, LV95 / EPSG:2056)
- Images: swisstopo SWISSIMAGE orthophotos (GeoTIFF, 1 km tiles)
- Image branch: frozen pretrained ResNet-50 (embeddings precomputed once)
- Point branch: PointNet trained from scratch, symmetric InfoNCE loss
- Evaluation: retrieval Recall@k, cosine similarity distributions, linear probe predicting the
  class composition (fractions per swissSURFACE3D class) of each patch, UMAP.

Your task: help me build the PREPROCESSING pipeline only. The rest comes afterward.

# How we work together (IMPORTANT)
- I want to stay in control. Do NOT make design decisions on your own.
- Whenever there is a choice (parameters, formats, libraries, filtering rules, file structure...),
  STOP and present 2-3 options with short pros/cons and your recommendation, then wait for my answer.
- Work step by step. After each step: show what you did, how you checked it, and wait for my OK
  before moving on. No long autonomous runs.
- Before downloading data: tell me which files, how many and the approximate size, and wait for confirmation.
- Before installing packages: list them and wait for confirmation.
- Always test on ONE tile first, then scale up.
- Keep a DECISIONS.md file logging every decision we take (what, why, date).
- Speed matters: prefer simple, working solutions over elegant ones. If something is getting
  complicated, tell me and propose a simpler alternative.
- Talk to me in Italian. Write code, comments, docstrings and README in English.
- Code must be clearly documented (it will be handed in and graded): small functions,
  docstrings, a README explaining how to run the pipeline.

# Pipeline steps (we go through them one at a time)
1. Environment check: OS, Python version, available packages, GPU. Propose a minimal
   requirements.txt (e.g. laspy[lazrs], rasterio, numpy, pandas, geopandas, matplotlib).
2. Data access: find out how to download swissSURFACE3D and SWISSIMAGE tiles for a given area
   (e.g. swisstopo STAC API at data.geo.admin.ch). Verify the collection names and that both
   products share the same 1 km tile grid; report what you find before writing download code.
   Also check if acquisition dates/years are available for both (needed to discuss temporal mismatch).
3. Load ONE LiDAR tile + matching orthophoto: report point count, available attributes,
   class codes and their frequencies, image resolution/size/CRS.
4- Alignment check not needed, we assume data are aligned. 
5. Patch extraction (decisions to discuss with me first):
   - patch size (current plan: 50 x 50 m)
   - patch positions (fixed grid vs grid with random offsets / multiple crops per tile)
   - points per patch (current plan: 1024) and sampling method (random vs farthest point sampling)
   - point features (normalized xyz relative to patch center, intensity, return number?)
   - image crop resized to 224 x 224 px
   - class mapping for the label fractions (which swissSURFACE3D classes, how to handle rare/unclassified)
   - filtering rules (patches with too few points, tile borders, no-data in the image)
6. Output format (discuss first). Expected per patch: point array, image crop, class fractions,
   plus one metadata table (patch_id, tile_id, center x/y, area/split, class fractions, acquisition years).
7. Train/test split by geographic area (whole tiles/areas, never random patches) to avoid spatial leakage.
8. Sanity checks + EDA figures: random patch examples (image + point cloud side by side),
   class-fraction distributions, number of patches per split.
9. (Later, separate step) Precompute ResNet-50 image embeddings for all patches and save them.


Start with step 1. Before writing any code, give me a short overview of how you would
structure the project folder and the scripts, and wait for my feedback.
