"""Tests for splitting, preprocessing and partitioning."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flids.data import Preprocessor, partition_dirichlet, partition_iid, split_data  # noqa: E402


@pytest.fixture
def toy_df():
    rng = np.random.default_rng(0)
    n = 1000
    return pd.DataFrame({
        "a": rng.normal(size=n),
        "b": rng.exponential(size=n),
        "Proto": rng.choice(["tcp", "udp"], n),
        "y": rng.choice(["Benign", "DoS", "Scan"], n, p=[0.6, 0.3, 0.1]),
    })


@pytest.fixture
def toy_cfg():
    return {"data": {"label_col": "y", "test_size": 0.2, "val_size": 0.1}}


def test_split_has_no_overlap(toy_df, toy_cfg):
    toy_df["row_id"] = range(len(toy_df))
    train, val, test = split_data(toy_df, toy_cfg, seed=0)
    ids = [set(d["row_id"]) for d in (train, val, test)]
    assert not ids[0] & ids[1]
    assert not ids[0] & ids[2]
    assert not ids[1] & ids[2]
    assert sum(len(s) for s in ids) == len(toy_df)


def test_split_is_repeatable(toy_df, toy_cfg):
    a = split_data(toy_df, toy_cfg, seed=1)[2]
    b = split_data(toy_df, toy_cfg, seed=1)[2]
    pd.testing.assert_frame_equal(a, b)


def test_preprocessor_fits_on_train_only(toy_df, toy_cfg):
    train, _, test = split_data(toy_df, toy_cfg, seed=0)
    pre = Preprocessor("y", ["Proto"]).fit(train)
    X_train, _ = pre.transform(train)
    X_test, y_test = pre.transform(test)
    # Numeric train features are standardised (mean near 0).
    assert np.allclose(X_train[:, :2].mean(axis=0), 0, atol=1e-5)
    assert X_test.shape[1] == X_train.shape[1]
    assert y_test.dtype == np.int64


def test_unseen_category_becomes_zeros(toy_df, toy_cfg):
    train, _, test = split_data(toy_df, toy_cfg, seed=0)
    pre = Preprocessor("y", ["Proto"]).fit(train)
    test = test.copy()
    test.loc[test.index[0], "Proto"] = "sctp"
    X, _ = pre.transform(test)
    assert X[0, -2:].sum() == 0


def test_iid_partition_covers_all():
    y = np.arange(100) % 3
    parts = partition_iid(y, 7, seed=0)
    all_idx = np.concatenate(parts)
    assert sorted(all_idx.tolist()) == list(range(100))


def test_dirichlet_partition_covers_all_and_is_skewed():
    y = np.repeat(np.arange(5), 400)
    parts = partition_dirichlet(y, 10, alpha=0.1, seed=0, min_samples=10)
    all_idx = np.concatenate(parts)
    assert sorted(all_idx.tolist()) == list(range(len(y)))
    # With small alpha, most clients are dominated by one class.
    top_share = [np.bincount(y[p], minlength=5).max() / len(p) for p in parts]
    assert np.mean(top_share) > 0.5


def test_missing_category_does_not_crash(toy_df, toy_cfg):
    toy_df.loc[toy_df.index[:20], "Proto"] = np.nan
    train, _, test = split_data(toy_df, toy_cfg, seed=0)
    pre = Preprocessor("y", ["Proto"]).fit(train)
    assert "MISSING" in pre.categories["Proto"]
    X, _ = pre.transform(test)
    assert np.isfinite(X).all()


def test_label_map_and_conflicts(tmp_path):
    from flids.data import load_and_clean
    df = pd.DataFrame({
        "a": [1, 1, 2, 3, 3, 4],
        "y": ["SYNScan", "UDPScan", "Benign", "DoS", "Benign", "DoS"],
    })
    path = tmp_path / "toy.csv"
    df.to_csv(path, index=False)
    cfg = {"data": {"raw_csv": str(path), "label_col": "y", "drop_cols": [],
                    "label_map": {"SYNScan": "PortScan", "UDPScan": "PortScan"},
                    "drop_conflicting": True}}
    out = load_and_clean(cfg)
    # a=1 rows merge into one PortScan row. a=3 has two labels, so it is dropped.
    assert sorted(out["a"].tolist()) == [1, 2, 4]
    assert "PortScan" in set(out["y"])