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
PATCHES_CSV = DATA_DIR / "processed" / "patches.csv"   # one row per patch, all tiles
PATCH_TILES_DIR = DATA_DIR / "processed" / "tiles"     # <tile>_points.npz
IMAGE_EMBEDDINGS = DATA_DIR / "image_embeddings.npz"   # frozen ResNet-50 embeddings

# --- Model input (D33) --------------------------------------------------------
# Features given to the PointNet, chosen among the six stored ones (D17).
# Shorten the list for an ablation, e.g. ["x", "y", "z"].
POINT_FEATURES = ["x", "y", "z", "intensity", "return_number", "number_of_returns"]
CENTER_Z = True  # subtract the patch median from z (removes the base height of the patch)

# --- Model (D34) --------------------------------------------------------------
# Widths of the per-point MLP of the PointNet; the last one is the size of the
# patch feature (the vector used by the linear probe).
POINTNET_WIDTHS = (64, 64, 64, 128, 1024)
IMAGE_EMBEDDING_DIM = 2048  # size of the frozen ResNet-50 embedding (D29)
EMBED_DIM = 128             # size of the space shared by points and images
# Hidden layer of each projection head; None = a single linear layer.
POINT_HEAD_HIDDEN = 512
IMAGE_HEAD_HIDDEN = None
TEMPERATURE = 0.07          # fixed temperature of the InfoNCE loss

# --- Contrastive training (D35) -----------------------------------------------
BATCH_SIZE = 256      # every patch is compared with the other 255 of its batch
LEARNING_RATE = 1e-3  # Adam, constant
EPOCHS = 100          # the saved model is the one with the lowest validation loss (D36)
AUGMENT = True       # random rotation around the vertical axis + jitter of x, y, z
JITTER_STD = 0.01     # standard deviation of the jitter: 0.01 * 25 m = 25 cm
SEED = 42
RUNS_DIR = PROJECT_ROOT / "runs"  # output of the training: models and logs
RUN_NAME = "linear_image_head"             # folder of the contrastive run in RUNS_DIR

# --- Linear-probe target (D31, D40, D41) --------------------------------------
# What the supervised reference and the linear probe predict:
#   "classes"  class fractions of the patch (D31), all patches;
#   "forest"   shares of deciduous and coniferous trees (D40), forest patches only.
# The outputs of 08 and 09 carry the target in their name. The contrastive training
# uses no target: it is the same for both.
TARGET = "forest"
# Parts of the target; they sum to 1. "other" is everything that is not in the named
# class groups, water included (D26).
FRACTION_GROUPS = {"classes": ["ground", "vegetation", "building", "other"],
                   "forest": ["deciduous", "coniferous"]}[TARGET]
FRACTION_KIND = "top"  # "classes" only: "top" = top-view fractions, "point" = share of points (D19)
FOREST_MIX_CSV = DATA_DIR / "forest_mix.csv"  # written by preprocessing/06b_forest_labels.py
FOREST_MIN_CELLS = 13  # "forest" only: a forest patch has at least 13 forest cells out of 25

# --- Linear probe, supervised reference and fine-tuning (D37, D44) ------------
LABEL_FRACTIONS = [0.01, 0.1, 1.0]  # share of the training patches whose labels are used
LABEL_DRAWS = 5        # random draws of the labelled patches for the shares below 1
# Starting weights of the PointNet in 08_train_supervised.py (D44):
#   False  random weights: the supervised reference;
#   True   the PointNet of the contrastive run RUN_NAME: fine-tuning.
FINETUNE = True
SUPERVISED_DIR = RUNS_DIR / f"supervised_{TARGET}"           # models of FINETUNE = False
FINETUNED_DIR = RUNS_DIR / RUN_NAME / f"finetuned_{TARGET}"  # models of FINETUNE = True
# Strengths of the L2 penalty on the weights of the linear probe: one probe is trained
# per value and the one with the lowest validation loss is used.
PROBE_PENALTIES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
PROBE_MAX_ITERATIONS = 500  # of L-BFGS, which trains each probe until convergence
