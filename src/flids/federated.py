"""Simple federated learning simulation.

All clients run on one machine, one after another.
This keeps runs fast, repeatable and easy to debug.

Each round:
1. The server sends the global model to every client.
2. Each client trains on its own data for a few local epochs.
3. Each client sends back its new model weights.
4. The server combines them with an aggregation rule.
"""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from flids.attacks import MODEL_ATTACKS, poison_update
from flids.train import make_loader, train_epochs


# ---------- Model <-> flat vector ----------

def get_vector(model: nn.Module) -> torch.Tensor:
    """All model weights as one flat vector."""
    return parameters_to_vector(model.parameters()).detach().clone()


def set_vector(model: nn.Module, vec: torch.Tensor) -> None:
    """Load a flat vector back into the model."""
    vector_to_parameters(vec, model.parameters())


# ---------- Aggregation rules ----------
# Every rule takes the client models (flat vectors), their sample counts
# and the aggregator settings. It returns the new global vector and a small
# info dict (for example, which client Krum picked).

def fedavg(updates: list, weights: list, params: dict = None):
    """Weighted mean of client models. Weight = number of local samples."""
    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.sum()
    stacked = torch.stack(updates)          # shape: (num_clients, num_params)
    return (w[:, None] * stacked).sum(dim=0), {}


def mean_unweighted(updates: list, weights: list, params: dict = None):
    """Plain mean of client models. Every client counts the same.

    A control for FedAvg: the same rule, but it ignores sample counts.
    It shows whether median or trimmed mean help because they are robust,
    or only because they give small clients the same weight as big ones.
    """
    return torch.stack(updates).mean(dim=0), {}


def krum(updates: list, weights: list, params: dict = None):
    """Krum (Blanchard et al., 2017).

    Each client gets a score: the sum of squared distances to its n - f - 2
    nearest other clients. The client with the lowest score is chosen, and its
    model becomes the new global model. f is the number of attackers we assume.
    """
    params = params or {}
    n = len(updates)
    f = params.get("krum_f", 2)
    k = n - f - 2
    if k < 1:
        raise ValueError(f"Krum needs n > f + 2. Got n={n}, f={f}.")
    stacked = torch.stack(updates)
    dists = torch.cdist(stacked, stacked) ** 2          # (n, n) squared distances
    scores = []
    for i in range(n):
        others = torch.cat([dists[i, :i], dists[i, i + 1:]])
        scores.append(torch.topk(others, k, largest=False).values.sum())
    chosen = int(torch.argmin(torch.stack(scores)))
    return stacked[chosen].clone(), {"krum_selected": chosen}


def median(updates: list, weights: list, params: dict = None):
    """Coordinate-wise median (Yin et al., 2018). Ignores sample counts."""
    stacked = torch.stack(updates)
    return stacked.median(dim=0).values, {}


def trimmed_mean(updates: list, weights: list, params: dict = None):
    """Coordinate-wise trimmed mean (Yin et al., 2018).

    For each weight, drop the largest and smallest trim_ratio share of client
    values, then take the mean of the rest. Ignores sample counts.
    """
    params = params or {}
    n = len(updates)
    b = int(params.get("trim_ratio", 0.1) * n)
    if 2 * b >= n:
        raise ValueError(f"trim_ratio too large for {n} clients.")
    stacked = torch.stack(updates)
    sorted_vals, _ = stacked.sort(dim=0)
    kept = sorted_vals[b:n - b] if b > 0 else sorted_vals
    return kept.mean(dim=0), {}


AGGREGATORS = {
    "fedavg": fedavg,
    "mean": mean_unweighted,
    "krum": krum,
    "median": median,
    "trimmed_mean": trimmed_mean,
}


# ---------- Client ----------

class Client:
    def __init__(self, cid: int, X: np.ndarray, y: np.ndarray, cfg: dict, seed: int,
                 malicious: bool = False, attack: str = "none", scale: float = 10.0):
        self.cid = cid
        self.X = X
        self.y = y              # already poisoned for data attacks (see run_federated.py)
        self.cfg = cfg
        self.seed = seed
        self.malicious = malicious
        self.attack = attack
        self.scale = scale

    @property
    def num_samples(self) -> int:
        return len(self.y)

    def local_train(self, global_model: nn.Module, round_idx: int) -> torch.Tensor:
        """Train a copy of the global model on local data. Return new weights."""
        f = self.cfg["federated"]
        model = copy.deepcopy(global_model)
        # Different shuffle each round and each client, but still repeatable.
        loader_seed = self.seed * 100_000 + round_idx * 1_000 + self.cid
        loader = make_loader(self.X, self.y, f["batch_size"], shuffle=True, seed=loader_seed)
        train_epochs(model, loader, epochs=f["local_epochs"], lr=f["lr"])
        local_vec = get_vector(model)
        if self.malicious and self.attack in MODEL_ATTACKS:
            local_vec = poison_update(local_vec, get_vector(global_model), self.attack, self.scale)
        return local_vec


# ---------- Server ----------

def run_round(global_model: nn.Module, clients: list, aggregator: str, round_idx: int,
              params: dict = None) -> dict:
    """One round of federated training. Updates global_model in place.

    Returns the aggregator's info dict.
    """
    updates, weights = [], []
    for client in clients:
        updates.append(client.local_train(global_model, round_idx))
        weights.append(client.num_samples)
    new_vec, info = AGGREGATORS[aggregator](updates, weights, params)
    set_vector(global_model, new_vec)
    return info
