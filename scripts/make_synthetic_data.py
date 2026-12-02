"""Make a small fake dataset with the same shape as 5G-NIDD.

Use it to test the pipeline before the real data is downloaded.
Results on this data mean nothing.

Usage:
    python scripts/make_synthetic_data.py --out data/raw/synthetic.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["Benign", "UDPFlood", "HTTPFlood", "SYNScan", "ICMPFlood"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw/synthetic.csv")
    parser.add_argument("--rows", type=int, default=20000)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    probs = [0.5, 0.2, 0.15, 0.1, 0.05]
    labels = rng.choice(CLASSES, size=args.rows, p=probs)
    shift = {c: i for i, c in enumerate(CLASSES)}

    df = pd.DataFrame({
        "Dur": rng.exponential(1.0, args.rows),
        "TotPkts": rng.poisson(10, args.rows),
        "TotBytes": rng.exponential(1000, args.rows),
        "Rate": rng.exponential(5, args.rows),
        "Proto": rng.choice(["tcp", "udp", "icmp"], args.rows),
        "State": rng.choice(["CON", "INT", "REQ"], args.rows),
        "SrcAddr": rng.choice(["10.0.0.1", "10.0.0.2"], args.rows),  # should be dropped
        "Attack Tool": labels,                                         # leaky, should be dropped
        "Attack Type": labels,
    })
    # Make classes separable so a model can learn something.
    for c in CLASSES:
        m = df["Attack Type"] == c
        df.loc[m, "Rate"] *= 1 + 3 * shift[c]
        df.loc[m, "TotPkts"] += 5 * shift[c]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
