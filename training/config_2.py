
"""Central configuration of the training phase.

All paths and parameters live here, so the scripts contain no hard-coded values.
The reasons behind each value are logged in DECISIONS.md.

The training code only needs numpy, pandas and torch: it does not import the
preprocessing code (which needs laspy and rasterio), so it also runs on the cluster.
"""

from pathlib import Path


# --- Paths (output of the preprocessing, D21 and D30) -------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

PATCHES_CSV = DATA_DIR / "processed" / "patches.csv"
PATCH_TILES_DIR = DATA_DIR / "processed" / "tiles"
IMAGE_EMBEDDINGS = DATA_DIR / "image_embeddings.npz"


# --- Model input (D33) --------------------------------------------------------

# Features provided to PointNet++.
# The first three features must be x, y, z because PointNet++ uses them
# for spatial sampling and neighborhood grouping.
POINT_FEATURES = [
    "x",
    "y",
    "z",
    "intensity",
    "return_number",
    "number_of_returns",
]

# Subtract the patch median from z.
# This removes the base height of the patch.
CENTER_Z = True


# --- Model: PointNet++ (D34) --------------------------------------------------

# Set Abstraction layer 1
# Samples 256 points and groups 32 neighbors around each sampled point.
SA1_NPOINTS = 256
SA1_K = 32
SA1_CHANNELS = (64, 64, 128)

# Set Abstraction layer 2
# Samples 64 points and groups 32 neighbors around each sampled point.
SA2_NPOINTS = 64
SA2_K = 32
SA2_CHANNELS = (128, 128, 256)

# Global feature extraction
GLOBAL_CHANNELS = (512, 1024)

# Output dimension of the PointNet++ encoder.
# Must match the input dimension of the point projection head.
POINTNET_OUTPUT_DIM = 1024

# Frozen ResNet-50 image embedding dimension.
IMAGE_EMBEDDING_DIM = 2048

# Dimension of the shared point-image embedding space.
EMBED_DIM = 128

# Hidden layer of each projection head.
# None means a single linear layer.
POINT_HEAD_HIDDEN = 512
IMAGE_HEAD_HIDDEN = None

# Fixed temperature of the InfoNCE loss.
TEMPERATURE = 0.07


# --- Contrastive training (D35) -----------------------------------------------

BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EPOCHS = 10

# Random rotation around the vertical axis and jitter of x, y, z.
AUGMENT = True

# Standard deviation of the jitter.
# 0.01 * 25 m = 25 cm.
JITTER_STD = 0.01

SEED = 42

RUNS_DIR = PROJECT_ROOT / "runs"

# Folder of the contrastive PointNet++ run.
RUN_NAME = "pointnet2_linear_image_head"


# --- Linear-probe target (D31, D40, D41) --------------------------------------

# What the supervised reference and linear probe predict:
#   "classes"  class fractions of the patch (D31), all patches;
#   "forest"   shares of deciduous and coniferous trees (D40), forest patches only.
#
# Contrastive training does not use these labels.
TARGET = "forest"

FRACTION_GROUPS = {
    "classes": ["ground", "vegetation", "building", "other"],
    "forest": ["deciduous", "coniferous"],
}[TARGET]

# "classes" only:
#   "top"   = top-view fractions
#   "point" = share of points
FRACTION_KIND = "top"

FOREST_MIX_CSV = DATA_DIR / "forest_mix.csv"

# A forest patch has at least 13 forest cells out of 25.
FOREST_MIN_CELLS = 13


# --- Linear probe, supervised reference and fine-tuning (D37, D44) ------------

# Share of training patches whose labels are used.
LABEL_FRACTIONS = [0.01, 0.1, 1.0]

# Number of random draws for label fractions below 1.
LABEL_DRAWS = 5

# Starting weights of the supervised training:
#   False = random PointNet++ weights (supervised reference)
#   True  = contrastively pretrained PointNet++ weights (fine-tuning)
FINETUNE = True

SUPERVISED_DIR = RUNS_DIR / f"supervised_{TARGET}"

FINETUNED_DIR = (
    RUNS_DIR
    / RUN_NAME
    / f"finetuned_{TARGET}"
)

# L2 penalties tested for the linear probe.
# The probe with the lowest validation loss is selected.
PROBE_PENALTIES = [
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
]

# Maximum number of L-BFGS iterations for each probe.
PROBE_MAX_ITERATIONS = 500
