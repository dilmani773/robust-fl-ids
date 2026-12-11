"""Step 3: federated training with FedAvg.

Usage:
    python scripts/run_federated.py --config configs/default.yaml --partition iid --seeds 0
    python scripts/run_federated.py --config configs/default.yaml --partition dirichlet --alpha 0.5 --seeds 0
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flids.attacks import ATTACKS, DATA_ATTACKS, choose_malicious, poison_labels  # noqa: E402
from flids.data import describe_partition, partition  # noqa: E402
from flids.federated import Client, get_vector, run_round, set_vector  # noqa: E402
from flids.model import build_model  # noqa: E402
from flids.train import compute_metrics, predict  # noqa: E402
from flids.utils import load_config, save_json, set_seed  # noqa: E402


def run_one(cfg: dict, data: dict, meta: dict, run_seed: int, aggregator: str, atk: dict) -> dict:
    classes = meta["classes"]
    benign_idx = classes.index(meta["benign_label"])
    f = cfg["federated"]

    set_seed(run_seed)

    # Split the training data across clients. The partition depends on the run seed.
    parts = partition(data["y_train"], cfg, seed=run_seed)
    table = describe_partition(parts, data["y_train"], classes)
    print(table.to_string())
    # Pick malicious clients. They change their own labels or their updates.
    bad = choose_malicious(len(parts), atk["fraction"], run_seed) if atk["type"] != "none" else []
    target_idx = classes.index(atk["target"])
    clients = []
    for k, idx in enumerate(parts):
        y_k = data["y_train"][idx]
        if k in bad and atk["type"] in DATA_ATTACKS:
            y_k = poison_labels(y_k, atk["type"], len(classes), target_idx, benign_idx, seed=run_seed * 100 + k)
        clients.append(Client(k, data["X_train"][idx], y_k, cfg, run_seed,
                              malicious=k in bad, attack=atk["type"], scale=atk["scale"]))
    if bad:
        print(f"Malicious clients: {bad} | attack: {atk['type']}")
        if atk["type"] == "targeted_flip":
            held = int(sum((data["y_train"][parts[k]] == target_idx).sum() for k in bad))
            print(f"Malicious clients hold {held} {atk['target']} flows to flip")

    model = build_model(meta["num_features"], len(classes), cfg)

    params = f.get("aggregator_params", {})
    krum_counts = np.zeros(len(clients), dtype=int)
    history = []
    best_f1, best_vec, best_round = -1.0, None, -1
    for r in range(1, f["rounds"] + 1):
        t0 = time.time()
        info = run_round(model, clients, aggregator, round_idx=r, params=params)
        if "krum_selected" in info:
            krum_counts[info["krum_selected"]] += 1
        val_m = compute_metrics(data["y_val"], predict(model, data["X_val"]), classes, benign_idx)
        history.append({"round": r, "val_macro_f1": val_m["macro_f1"], "val_accuracy": val_m["accuracy"]})
        print(f"  round {r:03d} | val macro F1 {val_m['macro_f1']:.4f} | {time.time() - t0:.1f}s")
        # Model selection uses validation only. The server holds this small set.
        if val_m["macro_f1"] > best_f1:
            best_f1, best_vec, best_round = val_m["macro_f1"], get_vector(model), r

    set_vector(model, best_vec)
    test_m = compute_metrics(data["y_test"], predict(model, data["X_test"]), classes, benign_idx)
    return {
        "run_seed": run_seed,
        "best_round": best_round,
        "best_val_macro_f1": best_f1,
        "test": test_m,
        "history": history,
        "client_sizes": table["total"].tolist(),
        # How many rounds Krum chose each client. Empty for other rules.
        "krum_selected_counts": krum_counts.tolist() if aggregator == "krum" else [],
        "malicious_clients": bad,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--partition", choices=["iid", "dirichlet"], default=None)
    parser.add_argument("--alpha", type=float, default=None, help="Dirichlet alpha")
    parser.add_argument("--aggregator", default="fedavg",
                        choices=["fedavg", "mean", "krum", "median", "trimmed_mean"])
    parser.add_argument("--rounds", type=int, default=None, help="Overrides rounds in the config")
    parser.add_argument("--attack", default="none", choices=ATTACKS)
    parser.add_argument("--mal-frac", type=float, default=0.2, help="Share of malicious clients")
    parser.add_argument("--target", default="UDPFlood", help="Class to hide, for targeted_flip")
    parser.add_argument("--scale", type=float, default=10.0, help="Boost factor, for the scale attack")
    parser.add_argument("--tag", default="", help="Extra text for the result file name")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.partition:
        cfg["federated"]["partition"] = args.partition
    if args.alpha is not None:
        cfg["federated"]["dirichlet_alpha"] = args.alpha
    if args.rounds is not None:
        cfg["federated"]["rounds"] = args.rounds

    proc = Path(cfg["data"]["processed_dir"])
    data = dict(np.load(proc / f"seed_{cfg['seed']}.npz"))
    with open(proc / f"seed_{cfg['seed']}_meta.json", encoding="utf-8") as fh:
        meta = json.load(fh)

    f = cfg["federated"]
    name = f"{args.aggregator}_{f['partition']}"
    if f["partition"] == "dirichlet":
        name += f"_a{f['dirichlet_alpha']}"
    atk = {"type": args.attack, "fraction": args.mal_frac, "target": args.target, "scale": args.scale}
    if args.attack != "none":
        name += f"_{args.attack}{int(round(args.mal_frac * 100))}"
    if args.tag:
        name += f"_{args.tag}"

    results = []
    for s in args.seeds:
        print(f"\n=== {name} | seed {s} ===")
        results.append(run_one(cfg, data, meta, s, args.aggregator, atk))

    f1s = np.array([r["test"]["macro_f1"] for r in results])
    summary = {
        "name": name,
        "test_macro_f1_mean": float(f1s.mean()),
        "test_macro_f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        "attack": atk,
        "runs": results,
        "config": cfg,
    }
    save_json(summary, f"results/runs/{name}.json")
    print(f"\n{name}: test macro F1 {f1s.mean():.4f} +/- {summary['test_macro_f1_std']:.4f}")


if __name__ == "__main__":
    main()
