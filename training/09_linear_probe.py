"""Linear probe: reading the target from the frozen PointNet feature (D37, D41).

Question: after the contrastive training, which never saw a label, how well can the
target of config.TARGET be read from the PointNet feature with ONE linear layer and
few labels? The target is a composition, i.e. fractions that sum to 1:
  "classes"  top-view fractions of ground, vegetation, building, other (all patches);
  "forest"   shares of deciduous and coniferous trees (forest patches only, D40).

  1. The PointNet of runs/<config.RUN_NAME>/best.pt is frozen and gives the 1024-d
     feature of every patch (the projection head is not used).
  2. A linear layer + softmax is trained on the features of the labelled training
     patches, with the cross-entropy against their fractions and an L2 penalty
     on the weights. It is trained once per penalty of config.PROBE_PENALTIES and the
     layer with the lowest validation loss is kept.
  3. The layer is evaluated on the test split.
This is repeated for every share of labels and every draw of the labelled patches
(data.label_draws).

Methods in the output:
  contrastive  the probe on the PointNet of the contrastive run;
  untrained    the same probe on a PointNet with random weights;
  image        the same probe on the frozen ResNet-50 embedding of the orthophoto
               (2048-d), i.e. on what the contrastive training tries to match (D43);
  supervised   the PointNets of 08_train_supervised.py trained from random weights
               (those found in runs/supervised_<target>/);
  finetuned    the same, started from the PointNet of the contrastive run (those found
               in runs/<config.RUN_NAME>/finetuned_<target>/, D44).

Output: runs/<config.RUN_NAME>/linear_probe_<target>.csv, one row per method, share
of labels and draw, with the mean absolute error (percentage points) and R2 of every
part of the target, their mean error and the accuracy on the dominant part. With the
two parts of "forest" the errors of the two parts are equal.

Run from the project root:  python training/09_linear_probe.py
"""

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

import config
from data import label_draws, labelled_subset, load_target_split
from evaluation import in_batches
from model import ContrastiveModel, SupervisedModel


def standardised(features):
    """Standardise the features {split: (N, D) tensor} of one method.

    Every feature is standardised with its mean and standard deviation over the
    training patches (no label is needed for that); constant features stay at 0.
    """
    mean, std = features["train"].mean(dim=0), features["train"].std(dim=0)
    std[std == 0] = 1
    return {split: (x - mean) / std for split, x in features.items()}


def fit_probe(x, y, penalty):
    """Train a linear layer + softmax on the features x and the class fractions y.

    Minimises the cross-entropy plus `penalty` times the sum of the squared weights.
    This L2 penalty keeps the weights small, which limits overfitting when the
    labelled patches are few. The problem has a single minimum; L-BFGS, the usual
    optimiser for such small problems (no learning rate to tune), goes to it.
    """
    probe = nn.Linear(x.shape[1], y.shape[1])
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optimizer = torch.optim.LBFGS(probe.parameters(), max_iter=config.PROBE_MAX_ITERATIONS,
                                  line_search_fn="strong_wolfe")

    def closure():
        """Compute the loss and its gradients (L-BFGS calls it several times)."""
        optimizer.zero_grad()
        loss = F.cross_entropy(probe(x), y) + penalty * probe.weight.pow(2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return probe


@torch.no_grad()
def val_loss(probe, x, y):
    """Cross-entropy of a probe on the validation features, without the penalty."""
    return F.cross_entropy(probe(x), y).item()


def fraction_metrics(predicted, true):
    """Compare predicted and true class fractions, two (N, groups) tensors.

    Returns, for every class group, the mean absolute error in percentage points and
    R2; then the mean of the errors and the accuracy on the dominant group (the group
    with the largest fraction is the same in the prediction and in the truth).
    """
    error = (predicted - true).abs().mean(dim=0) * 100
    r2 = 1 - ((predicted - true) ** 2).sum(dim=0) / ((true - true.mean(dim=0)) ** 2).sum(dim=0)
    metrics = {}
    for i, group in enumerate(config.FRACTION_GROUPS):
        metrics[f"mae_{group}"] = error[i].item()
        metrics[f"r2_{group}"] = r2[i].item()
    metrics["mae_mean"] = error.mean().item()
    metrics["dominant_accuracy"] = (predicted.argmax(dim=1) == true.argmax(dim=1)).float().mean().item()
    return metrics


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = {split: load_target_split(split) for split in ("train", "val", "test")}
    points = {split: tensors[0] for split, tensors in splits.items()}
    images = {split: tensors[1] for split, tensors in splits.items()}
    fractions = {split: tensors[2] for split, tensors in splits.items()}
    run_dir = config.RUNS_DIR / config.RUN_NAME

    contrastive = ContrastiveModel()
    contrastive.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    torch.manual_seed(config.SEED)
    encoders = {"contrastive": contrastive.encoder, "untrained": ContrastiveModel().encoder}
    # frozen features of every method: {method: {split: (N, D) tensor}}
    features = {method: {split: in_batches(encoder.to(device), device, p) for split, p in points.items()}
                for method, encoder in encoders.items()}
    features["image"] = images  # the ResNet-50 embedding of the orthophoto, no PointNet

    rows = []
    for method, raw in features.items():
        x = standardised(raw)
        for fraction, seed in label_draws():
            labelled = labelled_subset(len(x["train"]), fraction, seed)
            probes = [fit_probe(x["train"][labelled], fractions["train"][labelled], penalty)
                      for penalty in config.PROBE_PENALTIES]
            losses = [val_loss(probe, x["val"], fractions["val"]) for probe in probes]
            best = losses.index(min(losses))
            with torch.no_grad():
                predicted = probes[best](x["test"]).softmax(dim=1)
            rows.append({"method": method, "n_labels": len(labelled), "seed": seed,
                         "penalty": config.PROBE_PENALTIES[best],
                         **fraction_metrics(predicted, fractions["test"])})

    # PointNets trained on the labels by 08_train_supervised.py
    trained = {"supervised": config.SUPERVISED_DIR, "finetuned": config.FINETUNED_DIR}
    for method, folder in trained.items():
        for fraction, seed in label_draws():
            weights = folder / f"f{fraction:g}_s{seed}.pt"
            if weights.exists():
                model = SupervisedModel().to(device)
                model.load_state_dict(torch.load(weights, map_location=device))
                predicted = in_batches(model, device, points["test"]).softmax(dim=1)
                n_labels = len(labelled_subset(len(points["train"]), fraction, seed))
                rows.append({"method": method, "n_labels": n_labels, "seed": seed,
                             **fraction_metrics(predicted, fractions["test"])})

    results = pd.DataFrame(rows)
    results.to_csv(run_dir / f"linear_probe_{config.TARGET}.csv", index=False)
    r2 = "r2_building" if config.TARGET == "classes" else "r2_deciduous"
    summary = results.groupby(["n_labels", "method"])[["mae_mean", r2, "dominant_accuracy"]]
    print(f"Target \"{config.TARGET}\", test split, mean and standard deviation over the draws:")
    print(summary.agg(["mean", "std"]).round(2).to_string())


if __name__ == "__main__":
    main()
