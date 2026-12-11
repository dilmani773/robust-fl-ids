"""Tests for the federated code."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flids.federated import fedavg, get_vector, set_vector  # noqa: E402
from flids.model import MLP  # noqa: E402


def test_fedavg_equal_weights_is_mean():
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 6.0])
    assert torch.allclose(fedavg([a, b], [1, 1])[0], torch.tensor([2.0, 4.0]))


def test_fedavg_uses_sample_weights():
    a, b = torch.tensor([0.0]), torch.tensor([10.0])
    # Client b has 3 times more data, so the result is closer to b.
    assert torch.allclose(fedavg([a, b], [1, 3])[0], torch.tensor([7.5]))


def test_vector_round_trip():
    m1, m2 = MLP(5, 3), MLP(5, 3)
    set_vector(m2, get_vector(m1))
    assert torch.equal(get_vector(m1), get_vector(m2))


from flids.federated import krum, median, trimmed_mean  # noqa: E402


def test_median_ignores_one_outlier():
    ups = [torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([100.0])]
    out, _ = median(ups, [1, 1, 1])
    assert torch.allclose(out, torch.tensor([2.0]))


def test_trimmed_mean_drops_extremes():
    ups = [torch.tensor([v]) for v in [-100.0, 1.0, 2.0, 3.0, 100.0]]
    out, _ = trimmed_mean(ups, [1] * 5, {"trim_ratio": 0.2})
    assert torch.allclose(out, torch.tensor([2.0]))


def test_krum_picks_a_central_client():
    ups = [torch.tensor([0.0, 0.0]), torch.tensor([0.1, 0.0]), torch.tensor([0.0, 0.1]),
           torch.tensor([0.1, 0.1]), torch.tensor([50.0, 50.0])]
    out, info = krum(ups, [1] * 5, {"krum_f": 1})
    assert info["krum_selected"] != 4
    assert out.abs().max() < 1.0


def test_mean_ignores_sample_counts():
    from flids.federated import mean_unweighted
    a, b = torch.tensor([0.0]), torch.tensor([10.0])
    out, _ = mean_unweighted([a, b], [1, 3])
    assert torch.allclose(out, torch.tensor([5.0]))
