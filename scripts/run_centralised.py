"""Step 2: centralised baseline. This is the upper bound for all FL runs.

Usage:
    python scripts/run_centralised.py --config configs/default.yaml --seeds 0 1 2 3 4
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flids.model import build_model  # noqa: E402
from flids.train import compute_metrics, make_loader, predict, train_epochs  # noqa: E402
from flids.utils import load_config, save_json, set_seed  # noqa: E402


def run_one(cfg: dict, data_seed: int, run_seed: int) -> dict:
    proc = Path(cfg["data"]["processed_dir"])
    data = np.load(proc / f"seed_{data_seed}.npz")
    with open(proc / f"seed_{data_seed}_meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    classes = meta["classes"]
    benign_idx = classes.index(meta["benign_label"])

    set_seed(run_seed)
    model = build_model(meta["num_features"], len(classes), cfg)
    t = cfg["train"]
    loader = make_loader(data["X_train"], data["y_train"], t["batch_size"], shuffle=True, seed=run_seed)

    # Simple model selection on validation: keep the best epoch by macro F1.
    best_f1, best_state = -1.0, None
    for epoch in range(t["epochs"]):
        loss = train_epochs(model, loader, epochs=1, lr=t["lr"], weight_decay=t["weight_decay"])
        val_m = compute_metrics(data["y_val"], predict(model, data["X_val"]), classes, benign_idx)
        print(f"  epoch {epoch + 1:02d} | loss {loss:.4f} | val macro F1 {val_m['macro_f1']:.4f}")
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    # Test set is used once, at the very end.
    test_m = compute_metrics(data["y_test"], predict(model, data["X_test"]), classes, benign_idx)
    return {"run_seed": run_seed, "best_val_macro_f1": best_f1, "test": test_m}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_seed = cfg["seed"]  # same data split for every run
    results = []
    for s in args.seeds:
        print(f"Run with seed {s}")
        results.append(run_one(cfg, data_seed, s))

    f1s = np.array([r["test"]["macro_f1"] for r in results])
    accs = np.array([r["test"]["accuracy"] for r in results])
    summary = {
        "test_macro_f1_mean": float(f1s.mean()),
        "test_macro_f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        "test_accuracy_mean": float(accs.mean()),
        "runs": results,
        "config": cfg,
    }
    save_json(summary, "results/runs/centralised.json")
    print(f"\nTest macro F1: {f1s.mean():.4f} +/- {summary['test_macro_f1_std']:.4f}")
    print(f"Test accuracy: {accs.mean():.4f}")


if __name__ == "__main__":
    main()
