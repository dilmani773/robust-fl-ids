"""Step 1: clean, split and preprocess the raw CSV once.

Saves train, val and test arrays to data/processed/seed_<seed>.npz
so every later experiment uses exactly the same data.

Usage:
    python scripts/prepare_data.py --config configs/default.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flids.data import Preprocessor, load_and_clean, split_data  # noqa: E402
from flids.utils import load_config, set_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Overrides the seed in the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["seed"]
    set_seed(seed)

    df = load_and_clean(cfg)
    train, val, test = split_data(df, cfg, seed)
    print(f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,}")

    pre = Preprocessor(
        label_col=cfg["data"]["label_col"],
        categorical_cols=list(cfg["data"]["categorical_cols"]),
        log_transform=cfg["data"]["log_transform"],
    ).fit(train)

    X_train, y_train = pre.transform(train)
    X_val, y_val = pre.transform(val)
    X_test, y_test = pre.transform(test)

    out_dir = Path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"seed_{seed}.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
    )
    meta = {
        "seed": seed,
        "classes": pre.classes,
        "benign_label": cfg["data"]["benign_label"],
        "num_features": int(X_train.shape[1]),
        "numeric_cols": pre.numeric_cols,
        "categorical_cols": pre.categorical_cols,
        "train_class_counts": np.bincount(y_train, minlength=len(pre.classes)).tolist(),
        "test_class_counts": np.bincount(y_test, minlength=len(pre.classes)).tolist(),
    }
    with open(out_dir / f"seed_{seed}_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Features: {X_train.shape[1]} | Classes: {pre.classes}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
