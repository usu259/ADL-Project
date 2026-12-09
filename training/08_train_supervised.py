"""Supervised reference of the linear probe and fine-tuning (DECISIONS.md D37, D44).

The same PointNet with one linear layer is trained directly on the target of
config.TARGET (the class fractions, or the forest type on the forest patches), with
the labels of a share of the training patches. One model is trained for every share
of labels and every random draw of the labelled patches (data.label_draws): the same
patches the linear probe uses (09_linear_probe.py).

Same optimiser, learning rate, augmentation and number of epochs as the contrastive
training; the model with the lowest validation loss is saved. An epoch always has
as many batches as one pass over all the training patches that have the target, each
drawn at random among the labelled patches, so every model does the same number of steps.

config.FINETUNE chooses the starting weights of the PointNet: random (the supervised
reference) or those of the contrastive run config.RUN_NAME (fine-tuning). Nothing
else changes; the linear layer always starts from random weights.

Output, in runs/supervised_<target>/ or runs/<config.RUN_NAME>/finetuned_<target>/:
    f<share>_s<seed>.pt   weights of the model with the lowest validation loss
    log.csv               one row per model and epoch: train and validation loss

Run from the project root:  python training/08_train_supervised.py
"""

import pandas as pd
import torch
import torch.nn.functional as F

import config
from data import augment_points, label_draws, labelled_subset, load_target_split
from evaluation import in_batches
from model import ContrastiveModel, SupervisedModel


def train_epoch(model, points, fractions, labelled, optimizer, device):
    """Train for one epoch on batches drawn among the `labelled` patches; return the mean loss."""
    model.train()
    losses = []
    for _ in range(len(points) // config.BATCH_SIZE):
        batch = labelled[torch.randint(len(labelled), (config.BATCH_SIZE,))]
        batch_points = points[batch].to(device)
        if config.AUGMENT:
            batch_points = augment_points(batch_points)
        # cross-entropy with the fractions in place of a single right class
        loss = F.cross_entropy(model(batch_points), fractions[batch].to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_points, _, train_fractions = load_target_split("train")
    val_points, _, val_fractions = load_target_split("val")
    out_dir = config.FINETUNED_DIR if config.FINETUNE else config.SUPERVISED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if config.FINETUNE:  # the contrastive model: its PointNet is the start of every model
        contrastive = ContrastiveModel()
        contrastive.load_state_dict(torch.load(config.RUNS_DIR / config.RUN_NAME / "best.pt",
                                               map_location="cpu"))

    log = []
    for fraction, seed in label_draws():
        torch.manual_seed(config.SEED)
        labelled = labelled_subset(len(train_points), fraction, seed)
        model = SupervisedModel().to(device)
        if config.FINETUNE:
            model.encoder.load_state_dict(contrastive.encoder.state_dict())
        optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
        best = float("inf")
        for epoch in range(1, config.EPOCHS + 1):
            train_loss = train_epoch(model, train_points, train_fractions, labelled, optimizer, device)
            val_loss = F.cross_entropy(in_batches(model, device, val_points), val_fractions).item()
            log.append({"label_fraction": fraction, "seed": seed, "n_labels": len(labelled),
                        "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), out_dir / f"f{fraction:g}_s{seed}.pt")
        print(f"{len(labelled):5d} labels, seed {seed}: lowest validation loss {best:.3f}")


if __name__ == "__main__":
    main()
