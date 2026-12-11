"""Poisoning attacks from malicious clients.

Two families:

Data poisoning (the client trains honestly on wrong labels):
  label_flip     every label is changed to a random other class
  targeted_flip  one attack class is relabelled as benign

Model poisoning (the client edits its weights before sending them):
  sign_flip      sends the update in the opposite direction
  scale          sends the update multiplied by a large number

An "update" here is the change a client made in one round:
  update = local_weights - global_weights
"""

import numpy as np
import torch

ATTACKS = ["none", "label_flip", "targeted_flip", "sign_flip", "scale"]
DATA_ATTACKS = {"label_flip", "targeted_flip"}
MODEL_ATTACKS = {"sign_flip", "scale"}


def choose_malicious(num_clients: int, fraction: float, seed: int) -> list:
    """Pick which clients are malicious. Same seed gives the same clients."""
    k = int(round(fraction * num_clients))
    rng = np.random.default_rng(seed + 12345)
    return sorted(rng.choice(num_clients, size=k, replace=False).tolist())


def poison_labels(y: np.ndarray, attack: str, num_classes: int,
                  target_idx: int, benign_idx: int, seed: int) -> np.ndarray:
    """Return a poisoned copy of the labels. The original array is not changed."""
    y = y.copy()
    if attack == "label_flip":
        rng = np.random.default_rng(seed)
        # Add 1 to (C - 1) and wrap around, so every label becomes a different class.
        shift = rng.integers(1, num_classes, size=len(y))
        y = (y + shift) % num_classes
    elif attack == "targeted_flip":
        y[y == target_idx] = benign_idx
    return y


def poison_update(local_vec: torch.Tensor, global_vec: torch.Tensor,
                  attack: str, scale: float) -> torch.Tensor:
    """Change the weights a malicious client sends back."""
    delta = local_vec - global_vec
    if attack == "sign_flip":
        return global_vec - delta
    if attack == "scale":
        return global_vec + scale * delta
    return local_vec
