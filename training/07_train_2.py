"""Contrastive training of the point branch (DECISIONS.md D34-D36).

The PointNet and the two projection heads are trained with the symmetric InfoNCE
loss, so that the point cloud and the orthophoto of the same patch get close
embeddings. No class label is used.

After every epoch the model is evaluated on the validation split and the model with
the lowest validation loss is saved. The validation loss is computed like the
training loss (same batch size), so the two curves can be compared. The top-k
accuracy of the retrieval is logged too: every validation point cloud has to find
its own image among all validation patches.

Output, in runs/<config_2.RUN_NAME>/:
    best.pt   weights of the model with the lowest validation loss
    log.csv   one row per epoch: train loss, validation loss, top-1/5/10 accuracy

All parameters are in config_2.py. Uses the GPU if there is one.
Run from the project root:  python training/07_train.py
"""
import os
import sys


import pandas as pd
import torch

import config_2
from data import augment_points, load_split
from evaluation import in_batches, top_k_accuracy
from model_2 import ContrastiveModel, info_nce


def random_batches(n):
    """Return the indices 0..n-1 in random order, cut into batches of BATCH_SIZE.

    The incomplete last batch is dropped, so every patch always has the same number
    of negatives.
    """
    return torch.randperm(n).split(config_2.BATCH_SIZE)[:n // config_2.BATCH_SIZE]


def train_epoch(model, points, image_embeddings, optimizer, device):
    """Train for one epoch and return the mean loss."""
    model.train()
    losses = []
    for batch in random_batches(len(points)):
        batch_points = points[batch].to(device)
        if config_2.AUGMENT:
            batch_points = augment_points(batch_points)
        loss = info_nce(*model(batch_points, image_embeddings[batch].to(device)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)


def validate(model, points, image_embeddings, batches, device):
    """Return the validation loss (mean InfoNCE over the fixed `batches`) and the
    top-1/5/10 accuracy of the retrieval points -> image over the whole split."""
    z_points, z_images = in_batches(model, device, points, image_embeddings)
    losses = [info_nce(z_points[batch], z_images[batch]).item() for batch in batches]
    accuracy = top_k_accuracy(z_points, z_images)
    return {"val_loss": sum(losses) / len(losses), **{f"val_top{k}": v for k, v in accuracy.items()}}


def main():
    torch.manual_seed(config_2.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_points, train_images, _ = load_split("train")
    val_points, val_images, _ = load_split("val")
    val_batches = random_batches(len(val_points))  # drawn once: the same at every epoch
    model = ContrastiveModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config_2.LEARNING_RATE)
    run_dir = config_2.RUNS_DIR / config_2.RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Contrastive training on {device}: {len(train_points)} train and {len(val_points)} val patches")

    log, best = [], float("inf")
    for epoch in range(1, config_2.EPOCHS + 1):
        row = {"epoch": epoch,
               "train_loss": train_epoch(model, train_points, train_images, optimizer, device),
               **validate(model, val_points, val_images, val_batches, device)}
        log.append(row)
        pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)
        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save(model.state_dict(), run_dir / "best_Plus.pt")
        print(f"epoch {epoch:3d}  " + "  ".join(f"{name} {value:.3f}" for name, value in row.items()
                                                 if name != "epoch"))
    print(f"Lowest validation loss: {best:.3f}. Saved in {run_dir}")


if __name__ == "__main__":
    main()
