"""Tests for the federated code."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flids.federated import fedavg, get_vector, set_vector  # noqa: E402
from flids.model import MLP  # noqa: E402


def test_fedavg_equal_weights_is_mean():
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 6.0])
    assert torch.allclose(fedavg([a, b], [1, 1]), torch.tensor([2.0, 4.0]))


def test_fedavg_uses_sample_weights():
    a, b = torch.tensor([0.0]), torch.tensor([10.0])
    # Client b has 3 times more data, so the result is closer to b.
    assert torch.allclose(fedavg([a, b], [1, 3]), torch.tensor([7.5]))


def test_vector_round_trip():
    m1, m2 = MLP(5, 3), MLP(5, 3)
    set_vector(m2, get_vector(m1))
    assert torch.equal(get_vector(m1), get_vector(m2))
