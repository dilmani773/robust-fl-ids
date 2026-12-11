"""Training and evaluation. Shared by the centralised and federated code."""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)


def train_epochs(model: nn.Module, loader: DataLoader, epochs: int, lr: float, weight_decay: float = 0.0) -> float:
    """Train for some epochs. Returns the mean loss of the last epoch."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    last_loss = 0.0
    for _ in range(epochs):
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        last_loss = total / max(n, 1)
    return last_loss


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        logits = model(torch.from_numpy(X[i:i + batch_size]))
        preds.append(logits.argmax(dim=1).numpy())
    return np.concatenate(preds)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list, benign_idx: int) -> dict:
    """Metrics that stay honest under class imbalance."""
    per_class = recall_score(y_true, y_pred, labels=range(len(classes)), average=None, zero_division=0)

    is_attack = y_true != benign_idx
    pred_attack = y_pred != benign_idx
    # Detection rate: attacks flagged as any attack class.
    detection_rate = float(pred_attack[is_attack].mean()) if is_attack.any() else float("nan")
    # False alarm rate: benign flows flagged as attack.
    false_alarm_rate = float(pred_attack[~is_attack].mean()) if (~is_attack).any() else float("nan")
    # Share of attacks that slip through as benign. Main metric for targeted label flipping.
    attack_as_benign = float((~pred_attack[is_attack]).mean()) if is_attack.any() else float("nan")

    # For each class: share of its test flows that the model called benign.
    # For a targeted flip on class X, this is the main attack metric.
    as_benign = {}
    for k, c in enumerate(classes):
        m = y_true == k
        as_benign[c] = float((y_pred[m] == benign_idx).mean()) if m.any() else float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "detection_rate": detection_rate,
        "false_alarm_rate": false_alarm_rate,
        "attack_as_benign_rate": attack_as_benign,
        "per_class_recall": {c: float(r) for c, r in zip(classes, per_class)},
        "per_class_as_benign": as_benign,
    }
