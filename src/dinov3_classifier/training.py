"""Linear probe training on frozen DINOv3 CLS tokens."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve


class LinearProbe(nn.Module):
    """PyTorch linear probe supporting single-head and dual-head."""

    def __init__(self, in_dim: int = 384, num_heads: int = 1):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(num_heads)])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [head(x).squeeze(-1) for head in self.heads]

    def save(self, path: str):
        torch.save({"state_dict": self.state_dict(), "in_dim": self.heads[0].in_features, "num_heads": len(self.heads)}, path)

    @classmethod
    def load(cls, path: str) -> "LinearProbe":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(in_dim=ckpt["in_dim"], num_heads=ckpt["num_heads"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model


def train_logistic_regression(features: np.ndarray, labels: np.ndarray) -> LogisticRegression:
    """Train a sklearn logistic regression linear probe."""
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit(features, labels)
    return clf


def train_torch_probe(
    features: np.ndarray,
    labels: np.ndarray | list[np.ndarray],
    in_dim: int = 384,
    lr: float = 0.01,
    epochs: int = 200,
) -> LinearProbe:
    """Train a PyTorch linear probe. Supports single-head (labels is 1D) or dual-head (labels is list of 2 arrays)."""
    x = torch.from_numpy(features).float()
    if isinstance(labels, list):
        num_heads = len(labels)
        y_list = [torch.from_numpy(l).float() for l in labels]
    else:
        num_heads = 1
        y_list = [torch.from_numpy(labels).float()]

    model = LinearProbe(in_dim, num_heads)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(x)
        loss = sum(criterion(logits[i], y_list[i]) for i in range(num_heads))
        loss.backward()
        optimizer.step()

    model.eval()
    return model


def evaluate_proba(y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    """Compute AP and PR curve data."""
    ap = average_precision_score(y_true, y_proba)
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    return {"ap": ap, "precision": precision, "recall": recall, "thresholds": thresholds}