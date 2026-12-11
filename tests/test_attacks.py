"""Tests for the poisoning attacks."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flids.attacks import choose_malicious, poison_labels, poison_update  # noqa: E402


def test_choose_malicious_is_repeatable_and_sized():
    a = choose_malicious(20, 0.2, seed=0)
    b = choose_malicious(20, 0.2, seed=0)
    assert a == b and len(a) == 4 and len(set(a)) == 4


def test_no_malicious_at_zero():
    assert choose_malicious(20, 0.0, seed=0) == []


def test_label_flip_changes_every_label():
    y = np.repeat(np.arange(5), 100)
    y2 = poison_labels(y, "label_flip", 5, target_idx=1, benign_idx=0, seed=0)
    assert (y2 != y).all()
    assert y2.min() >= 0 and y2.max() < 5


def test_targeted_flip_only_changes_target():
    y = np.array([0, 1, 2, 1, 3])
    y2 = poison_labels(y, "targeted_flip", 4, target_idx=1, benign_idx=0, seed=0)
    assert y2.tolist() == [0, 0, 2, 0, 3]
    assert y.tolist() == [0, 1, 2, 1, 3]  # original untouched


def test_sign_flip_and_scale():
    g = torch.tensor([1.0, 1.0])
    local = torch.tensor([2.0, 0.0])          # delta = [1, -1]
    assert torch.allclose(poison_update(local, g, "sign_flip", 10), torch.tensor([0.0, 2.0]))
    assert torch.allclose(poison_update(local, g, "scale", 10), torch.tensor([11.0, -9.0]))
    assert torch.equal(poison_update(local, g, "none", 10), local)
