"""Print one table of all finished runs in results/runs/.

Usage:
    python scripts/summarize_results.py

Also saves the table to results/summary.csv.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    run_dir = Path("results/runs")
    rows = []
    for path in sorted(run_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        runs = r.get("runs", [])
        if not runs:
            continue
        f1 = np.array([x["test"]["macro_f1"] for x in runs])
        acc = np.array([x["test"]["accuracy"] for x in runs])
        far = np.array([x["test"]["false_alarm_rate"] for x in runs])
        row = {
            "run": path.stem,
            "seeds": len(runs),
            "macro_f1_mean": f1.mean(),
            "macro_f1_std": f1.std(ddof=1) if len(f1) > 1 else 0.0,
            "macro_f1_min": f1.min(),
            "macro_f1_max": f1.max(),
            "accuracy_mean": acc.mean(),
            "false_alarm_mean": far.mean(),
        }
        atk = r.get("attack", {"type": "none"})
        row["attack"] = atk["type"]
        if atk["type"] == "targeted_flip":
            t = atk["target"]
            row[f"target_as_benign"] = np.mean([x["test"]["per_class_as_benign"][t] for x in runs])
        if "best_round" in runs[0]:
            row["best_round_mean"] = np.mean([x["best_round"] for x in runs])
        # Mean recall for each class across seeds.
        for cls in runs[0]["test"]["per_class_recall"]:
            row[f"recall_{cls}"] = np.mean([x["test"]["per_class_recall"][cls] for x in runs])
        rows.append(row)

    if not rows:
        print("No results found in results/runs/")
        return

    df = pd.DataFrame(rows).set_index("run")
    df.to_csv("results/summary.csv")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print(df.round(3).T.to_string())
    print("\nSaved to results/summary.csv")


if __name__ == "__main__":
    main()
