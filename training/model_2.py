
"""
Models of the training phase and the InfoNCE loss (DECISIONS.md D34, D37).

    points (B, N, F) -- PointNet++ Encoder --> patch feature (B, 1024) -- point head --> (B, 128)
    ResNet-50 embedding (B, 2048) ----------------------------------------- image head --> (B, 128)

The two outputs are L2-normalised vectors of the same shared space. The symmetric
InfoNCE loss pulls together the two embeddings of the same patch and pushes apart
those of different patches of the batch.

PointNet++ uses hierarchical set abstraction:
sampling -> local grouping -> local PointNet -> global feature aggregation.

All sizes are set in config.py.

Quick check with random inputs, from the project root: python training/model.py
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

import config


# ============================================================
# PLUS: PointNet++ helper functions
# ============================================================

def square_distance(src, dst):
    """Squared pairwise distances: (B, N, M)."""
    return (
        torch.sum(src ** 2, dim=-1, keepdim=True)
        - 2 * torch.matmul(src, dst.transpose(1, 2))
        + torch.sum(dst ** 2, dim=-1).unsqueeze(1)
    ).clamp_min(0)


def index_points(points, idx):
    """Gather points using batched indices."""
    batch_size = points.shape[0]

    batch_indices = torch.arange(
        batch_size, device=points.device
    ).view(batch_size, *([1] * (idx.ndim - 1)))

    return points[batch_indices, idx]


def farthest_point_sample(xyz, n_samples):
    """
    Farthest Point Sampling (FPS).

    xyz: (B, N, 3)
    returns: (B, n_samples)
    """
    B, N, _ = xyz.shape

    centroids = torch.zeros(
        B, n_samples, dtype=torch.long, device=xyz.device
    )

    distance = torch.full(
        (B, N), float("inf"), device=xyz.device
    )

    farthest = torch.randint(N, (B,), device=xyz.device)
    batch_indices = torch.arange(B, device=xyz.device)

    for i in range(n_samples):
        centroids[:, i] = farthest

        centroid = xyz[batch_indices, farthest].unsqueeze(1)

        dist = torch.sum((xyz - centroid) ** 2, dim=-1)

        distance = torch.minimum(distance, dist)

        farthest = torch.max(distance, dim=-1)[1]

    return centroids


def query_knn(xyz, centers, k):
    """
    Find k nearest neighbors for every center.

    xyz:     (B, N, 3)
    centers: (B, S, 3)
    returns: (B, S, k)
    """
    distances = square_distance(centers, xyz)

    return distances.topk(
        k, dim=-1, largest=False
    )[1]


# ============================================================
# PLUS: PointNet++ Set Abstraction Layer
# ============================================================

class SetAbstraction(nn.Module):
    """
    PointNet++ Set Abstraction.

    Steps:
    1. Farthest Point Sampling
    2. Local neighborhood grouping
    3. Shared MLP
    4. Max pooling over local neighborhoods
    """

    def __init__(self, n_samples, k, in_channels, mlp_channels):
        super().__init__()

        self.n_samples = n_samples
        self.k = k

        layers = []

        for n_in, n_out in zip(
            (in_channels, *mlp_channels[:-1]),
            mlp_channels
        ):
            layers += [
                nn.Conv2d(n_in, n_out, 1),
                nn.BatchNorm2d(n_out),
                nn.ReLU()
            ]

        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, features):
        """
        xyz:      (B, N, 3)
        features: (B, N, C)
        """

        B, N, _ = xyz.shape

        # 1. Sample representative points
        center_idx = farthest_point_sample(
            xyz, min(self.n_samples, N)
        )

        new_xyz = index_points(xyz, center_idx)

        # 2. Find local neighborhoods
        neighbor_idx = query_knn(
            xyz, new_xyz, min(self.k, N)
        )

        grouped_xyz = index_points(xyz, neighbor_idx)

        # Relative coordinates
        grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)

        grouped_features = index_points(
            features, neighbor_idx
        )

        # Combine relative XYZ and point features
        grouped = torch.cat(
            [grouped_xyz, grouped_features], dim=-1
        )

        # 3. Local PointNet
        grouped = grouped.permute(0, 3, 1, 2)

        grouped = self.mlp(grouped)

        # 4. Max pooling over neighborhood points
        new_features = grouped.max(dim=-1).values

        new_features = new_features.transpose(1, 2)

        return new_xyz, new_features


# ============================================================
# PLUS: PointNet++ Encoder (replaces vanilla PointNet)
# ============================================================

class PointNetEncoder(nn.Module):
    """
    PointNet++ encoder.

    Input:  (B, N, 6)
    Output: (B, 1024)

    Hierarchical feature extraction using local neighborhoods.
    """

    def __init__(self, in_features=6):
        super().__init__()

        if in_features < 3:
            raise ValueError(
                "PointNet++ requires at least 3 features (XYZ coordinates)."
            )

        # First Set Abstraction:
        # N points -> 256 centers
        self.sa1 = SetAbstraction(
            n_samples=256,
            k=32,
            in_channels=in_features,
            mlp_channels=(64, 64, 128)
        )

        # Second Set Abstraction:
        # 256 centers -> 64 centers
        self.sa2 = SetAbstraction(
            n_samples=64,
            k=32,
            in_channels=128 + 3,
            mlp_channels=(128, 128, 256)
        )

        # Global feature extraction
        self.global_mlp = nn.Sequential(
            nn.Conv1d(256 + 3, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Conv1d(512, 1024, 1),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )

    def forward(self, points):
        """
        points: (B, N, in_features)
        returns: (B, 1024)
        """

        # First three features must be XYZ coordinates
        xyz = points[:, :, :3]

        # Remaining point features
        features = points[:, :, 3:]

        # First abstraction level
        xyz1, features1 = self.sa1(xyz, features)

        # Second abstraction level
        xyz2, features2 = self.sa2(xyz1, features1)

        # Global feature extraction
        x = torch.cat(
            [xyz2, features2], dim=-1
        )

        x = x.transpose(1, 2)

        x = self.global_mlp(x)

        # Global max pooling
        return x.max(dim=2).values


# ============================================================
# Original projection head (unchanged)
# ============================================================

def projection_head(n_in, n_out, hidden=None):
    """Return the layers that map a feature to the shared space.

    One linear layer if hidden is None, otherwise an MLP with one hidden layer.
    """
    if hidden is None:
        return nn.Linear(n_in, n_out)

    return nn.Sequential(
        nn.Linear(n_in, hidden),
        nn.ReLU(),
        nn.Linear(hidden, n_out)
    )


# ============================================================
# PLUS: ContrastiveModel constructor adapted to PointNet++
# ============================================================

class ContrastiveModel(nn.Module):
    """
    Point branch (PointNet++ + head) and image branch
    (head on the frozen ResNet-50 embedding).
    """

    def __init__(self):
        super().__init__()

        # PLUS: PointNet++ no longer uses POINTNET_WIDTHS
        self.encoder = PointNetEncoder(
            in_features=len(config.POINT_FEATURES)
        )

        # Encoder still outputs 1024 features
        self.point_head = projection_head(
            1024,
            config.EMBED_DIM,
            config.POINT_HEAD_HIDDEN
        )

        self.image_head = projection_head(
            config.IMAGE_EMBEDDING_DIM,
            config.EMBED_DIM,
            config.IMAGE_HEAD_HIDDEN
        )

    def forward(self, points, image_embeddings):
        """Return point and image embeddings as unit vectors."""

        z_points = F.normalize(
            self.point_head(self.encoder(points)), dim=1
        )

        z_images = F.normalize(
            self.image_head(image_embeddings), dim=1
        )

        return z_points, z_images


# ============================================================
# PLUS: SupervisedModel constructor adapted to PointNet++
# ============================================================

class SupervisedModel(nn.Module):
    """
    Reference model (D37): PointNet++ encoder trained directly on labels.
    """

    def __init__(self):
        super().__init__()

        # PLUS: Use PointNet++ instead of vanilla PointNet
        self.encoder = PointNetEncoder(
            in_features=len(config.POINT_FEATURES)
        )

        self.classifier = nn.Linear(
            1024,
            len(config.FRACTION_GROUPS)
        )

    def forward(self, points):
        """points (B, N, F) -> scores before softmax."""
        return self.classifier(self.encoder(points))


# ============================================================
# Original InfoNCE loss (unchanged)
# ============================================================

def info_nce(z_points, z_images):
    """
    Symmetric InfoNCE loss of a batch of matching point/image vectors.
    """

    logits = z_points @ z_images.T / config.TEMPERATURE

    target = torch.arange(
        len(logits), device=logits.device
    )

    return (
        F.cross_entropy(logits, target)
        + F.cross_entropy(logits.T, target)
    ) / 2


# ============================================================
# PLUS: Updated quick check for PointNet++
# ============================================================

if __name__ == "__main__":

    torch.manual_seed(0)

    model = ContrastiveModel().eval()

    points = torch.randn(
        2, 1024, len(config.POINT_FEATURES)
    )

    images = torch.randn(
        2, config.IMAGE_EMBEDDING_DIM
    )

    with torch.no_grad():

        z_points, z_images = model(points, images)

        # Shuffle the input point order
        z_shuffled, _ = model(
            points[:, torch.randperm(1024)], images
        )

    # Check output shapes
    assert z_points.shape == z_images.shape == (
        2, config.EMBED_DIM
    )

    # Check L2 normalization
    assert torch.allclose(
        z_points.norm(dim=1),
        torch.ones(2),
        atol=1e-5
    )

    # Check point-order invariance
    assert torch.allclose(
        z_points,
        z_shuffled,
        atol=1e-5
    ), "The point order changes the embedding"

    # Check InfoNCE
    z = F.normalize(
        torch.randn(8, config.EMBED_DIM), dim=1
    )

    assert info_nce(z, z) < 0.01
    assert info_nce(z, z.roll(1, dims=0)) > 0.01

    print("PointNet++ model check successful.")
    print("Output shape:", z_points.shape)
    print("Point order invariance: OK")
    print("L2 normalization: OK")
    print(
        f"Untrained model loss: {info_nce(z_points, z_images):.2f}"
    )
