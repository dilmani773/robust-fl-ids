"""Simple federated learning simulation.

All clients run on one machine, one after another.
This keeps runs fast, repeatable and easy to debug.

Each round:
1. The server sends the global model to every client.
2. Each client trains on its own data for a few local epochs.
3. Each client sends back its new model weights.
4. The server combines them with an aggregation rule (FedAvg for now).
"""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from flids.train import make_loader, train_epochs


# ---------- Model <-> flat vector ----------

def get_vector(model: nn.Module) -> torch.Tensor:
    """All model weights as one flat vector."""
    return parameters_to_vector(model.parameters()).detach().clone()


def set_vector(model: nn.Module, vec: torch.Tensor) -> None:
    """Load a flat vector back into the model."""
    vector_to_parameters(vec, model.parameters())


# ---------- Aggregation rules ----------

def fedavg(updates: list, weights: list) -> torch.Tensor:
    """Weighted mean of client models. Weight = number of local samples."""
    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.sum()
    stacked = torch.stack(updates)          # shape: (num_clients, num_params)
    return (w[:, None] * stacked).sum(dim=0)


AGGREGATORS = {
    "fedavg": fedavg,
    # Week 5: krum, median, trimmed_mean go here.
}


# ---------- Client ----------

class Client:
    def __init__(self, cid: int, X: np.ndarray, y: np.ndarray, cfg: dict, seed: int):
        self.cid = cid
        self.X = X
        self.y = y
        self.cfg = cfg
        self.seed = seed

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
        return get_vector(model)


# ---------- Server ----------

def run_round(global_model: nn.Module, clients: list, aggregator: str, round_idx: int) -> None:
    """One round of federated training. Updates global_model in place."""
    updates, weights = [], []
    for client in clients:
        updates.append(client.local_train(global_model, round_idx))
        weights.append(client.num_samples)
    new_vec = AGGREGATORS[aggregator](updates, weights)
    set_vector(global_model, new_vec)
