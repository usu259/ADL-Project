"""Models of the training phase and the InfoNCE loss (DECISIONS.md D34, D37).

    points (B, N, F) -- PointNetEncoder --> patch feature (B, 1024) -- point head --> (B, 128)
    ResNet-50 embedding (B, 2048) ------------------------------------ image head --> (B, 128)

The two outputs are L2-normalised vectors of the same shared space. The symmetric
InfoNCE loss pulls together the two embeddings of the same patch and pushes apart
those of different patches of the batch. All sizes are set in config.py.

Quick check with random inputs, from the project root:  python training/model.py
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

import config


class PointNetEncoder(nn.Module):
    """Vanilla PointNet: the same small MLP on every point, then a max over the points."""

    def __init__(self, in_features=6, widths=(64, 64, 64, 128, 1024)):
        super().__init__()
        layers = []
        for n_in, n_out in zip((in_features, *widths), widths):
            # Conv1d with kernel 1 = the same Linear layer applied to every point
            layers += [nn.Conv1d(n_in, n_out, 1), nn.BatchNorm1d(n_out), nn.ReLU()]
        self.point_mlp = nn.Sequential(*layers)

    def forward(self, points):
        """points: (B, N, in_features) -> patch feature (B, widths[-1])."""
        x = self.point_mlp(points.transpose(1, 2))  # (B, widths[-1], N)
        return x.max(dim=2).values                   # max over the points: their order does not matter


def projection_head(n_in, n_out, hidden=None):
    """Return the layers that map a feature to the shared space.

    One linear layer if `hidden` is None, otherwise an MLP with one hidden layer.
    """
    if hidden is None:
        return nn.Linear(n_in, n_out)
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))


class ContrastiveModel(nn.Module):
    """Point branch (PointNet + head) and image branch (head on the frozen ResNet-50 embedding)."""

    def __init__(self):
        super().__init__()
        self.encoder = PointNetEncoder(len(config.POINT_FEATURES), config.POINTNET_WIDTHS)
        self.point_head = projection_head(config.POINTNET_WIDTHS[-1], config.EMBED_DIM,
                                          config.POINT_HEAD_HIDDEN)
        self.image_head = projection_head(config.IMAGE_EMBEDDING_DIM, config.EMBED_DIM,
                                          config.IMAGE_HEAD_HIDDEN)

    def forward(self, points, image_embeddings):
        """Return the point and the image embeddings of a batch, as unit vectors (B, EMBED_DIM)."""
        z_points = F.normalize(self.point_head(self.encoder(points)), dim=1)
        z_images = F.normalize(self.image_head(image_embeddings), dim=1)
        return z_points, z_images


class SupervisedModel(nn.Module):
    """Reference model (D37): the same PointNet encoder trained directly on the labels.

    One linear layer on the patch feature gives a score per class group; the softmax
    of the scores is the predicted class composition of the patch.
    """

    def __init__(self):
        super().__init__()
        self.encoder = PointNetEncoder(len(config.POINT_FEATURES), config.POINTNET_WIDTHS)
        self.classifier = nn.Linear(config.POINTNET_WIDTHS[-1], len(config.FRACTION_GROUPS))

    def forward(self, points):
        """points (B, N, F) -> scores (B, number of class groups), before the softmax."""
        return self.classifier(self.encoder(points))


def info_nce(z_points, z_images):
    """Symmetric InfoNCE loss of a batch of matching (point, image) unit vectors.

    Row i of both inputs belongs to the same patch. Each point embedding has to pick
    its own image among the B images of the batch, and each image its own point
    cloud; the loss is the mean of the two cross-entropies.
    """
    logits = z_points @ z_images.T / config.TEMPERATURE       # (B, B) scaled cosine similarities
    target = torch.arange(len(logits), device=logits.device)  # the match is on the diagonal
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


if __name__ == "__main__":
    torch.manual_seed(0)
    model = ContrastiveModel().eval()
    points = torch.randn(8, 1024, len(config.POINT_FEATURES))
    images = torch.randn(8, config.IMAGE_EMBEDDING_DIM)
    with torch.no_grad():
        z_points, z_images = model(points, images)
        z_shuffled, _ = model(points[:, torch.randperm(1024)], images)
    assert z_points.shape == z_images.shape == (8, config.EMBED_DIM)
    assert torch.allclose(z_points.norm(dim=1), torch.ones(8), atol=1e-5)
    assert torch.allclose(z_points, z_shuffled, atol=1e-5), "the point order changes the embedding"
    z = F.normalize(torch.randn(8, config.EMBED_DIM), dim=1)  # random vectors: right pairs ~0, wrong pairs large
    assert info_nce(z, z) < 0.01 < info_nce(z, z.roll(1, dims=0))
    print(f"ok: shapes, unit norm, point-order invariance; loss of the untrained model "
          f"{info_nce(z_points, z_images):.2f} (chance: log(8) = {math.log(8):.2f})")
