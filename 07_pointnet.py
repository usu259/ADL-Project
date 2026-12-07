import torch
from torch import nn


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
        """points: (B, N, in_features) -> global feature (B, widths[-1])."""
        x = self.point_mlp(points.transpose(1, 2))  # (B, widths[-1], N)
        return x.max(dim=2).values                   # max over the points: their order does not matter

#### to test it####

import numpy as np

model = PointNetEncoder()
with np.load("data/processed/tiles/2697-1261_points.npz") as f:
    points = torch.from_numpy(f["points"][:8])   # (8, 1024, 6) float32
print(model(points).shape)                        # torch.Size([8, 1024])