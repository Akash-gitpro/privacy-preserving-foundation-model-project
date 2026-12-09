"""Skeleton-sequence classifiers on COCO-17 keypoints: a compact ST-GCN and a GRU.

Input ``(B, C, T, V)`` with ``C = 5`` channels (x, y, conf, vx, vy), ``V = 17``
joints. Output: logits ``(B, num_labels)``.

``stgcn`` follows Yan et al., AAAI 2018 (spatial-configuration partitioning:
self / towards the hips / away from the hips, learnable edge importance), with
fewer and narrower blocks so it trains in minutes on a laptop CPU or GPU.
``gru`` is the simpler recurrent baseline: per-frame joint vector -> 2-layer
bidirectional GRU -> mean+max pooling.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

from ..vision.pose import SKELETON_EDGES
from .features import IN_CHANNELS, NUM_JOINTS

ROOTS = (11, 12)  # hips are the centre of the graph


def hop_distance(num_nodes: int = NUM_JOINTS, edges=SKELETON_EDGES, roots=ROOTS) -> np.ndarray:
    """Graph distance of every joint to the nearest hip (BFS)."""
    nbrs: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
    for a, b in edges:
        nbrs[a].append(b)
        nbrs[b].append(a)
    dist = np.full(num_nodes, np.inf)
    q = deque(roots)
    for r in roots:
        dist[r] = 0
    while q:
        u = q.popleft()
        for v in nbrs[u]:
            if dist[v] == np.inf:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def spatial_adjacency(num_nodes: int = NUM_JOINTS, edges=SKELETON_EDGES) -> np.ndarray:
    """``(3, V, V)`` normalised adjacency: self links, centripetal and centrifugal neighbours."""
    dist = hop_distance(num_nodes, edges)
    A = np.zeros((3, num_nodes, num_nodes), np.float32)
    A[0] = np.eye(num_nodes)
    for a, b in edges:
        for i, j in ((a, b), (b, a)):
            # message j -> i goes to partition 1 if j is closer to the hips than i, else partition 2
            A[1 if dist[j] < dist[i] else 2, i, j] = 1.0
    deg = A.sum((0, 2))  # neighbours of each node over all partitions
    return A / np.maximum(deg, 1)[None, :, None]


class GraphConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, A: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("A", A)
        self.importance = nn.Parameter(torch.ones_like(A))
        self.conv = nn.Conv2d(c_in, c_out * A.shape[0], 1)
        self.k = A.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t, v = x.shape
        x = self.conv(x).view(b, self.k, -1, t, v)
        return torch.einsum("bkctv,kwv->bctw", x, self.A * self.importance)


class STGCNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, A: torch.Tensor, stride: int = 1, dropout: float = 0.2, kt: int = 9) -> None:
        super().__init__()
        self.gcn = GraphConv(c_in, c_out, A)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, (kt, 1), (stride, 1), (kt // 2, 0)),
            nn.BatchNorm2d(c_out), nn.Dropout(dropout),
        )
        if c_in == c_out and stride == 1:
            self.res: nn.Module = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(c_in, c_out, 1, (stride, 1)), nn.BatchNorm2d(c_out))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.tcn(self.gcn(x)) + self.res(x))


class STGCN(nn.Module):
    def __init__(
        self,
        in_channels: int = IN_CHANNELS,
        num_labels: int = 2,
        channels: tuple[int, ...] = (32, 64, 64, 128),
        strides: tuple[int, ...] = (1, 2, 1, 2),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        A = torch.from_numpy(spatial_adjacency())
        self.data_bn = nn.BatchNorm1d(in_channels * NUM_JOINTS)
        blocks, c = [], in_channels
        for co, s in zip(channels, strides, strict=True):
            blocks.append(STGCNBlock(c, co, A, s, dropout))
            c = co
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(c, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(b, v * c, t)).view(b, v, c, t).permute(0, 2, 3, 1)
        x = self.blocks(x)
        return self.fc(x.mean((2, 3)))


class PoseGRU(nn.Module):
    def __init__(self, in_channels: int = IN_CHANNELS, num_labels: int = 2, hidden: int = 128, layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        d = in_channels * NUM_JOINTS
        self.inp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.ReLU(inplace=True))
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, num_labels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, v = x.shape
        h, _ = self.gru(self.inp(x.permute(0, 2, 1, 3).reshape(b, t, c * v)))
        return self.fc(torch.cat([h.mean(1), h.amax(1)], -1))


POSE_MODELS = {"stgcn": STGCN, "gru": PoseGRU}


def build_pose_model(arch: str = "stgcn", **kwargs) -> nn.Module:
    if arch not in POSE_MODELS:
        raise ValueError(f"unknown pose model {arch!r}; choose from {tuple(POSE_MODELS)}")
    return POSE_MODELS[arch](**kwargs)
