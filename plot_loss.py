"""Plot the training loss curve (mean over each logging interval) from runs/<name>/loss.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv)))
    steps = [int(r["step"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    plt.rcParams.update({"font.size": 8})
    plt.figure(figsize=(3.6, 2.1))
    plt.plot(steps, loss, lw=1.0)
    plt.yscale("log")
    ticks = [0.02, 0.03, 0.05, 0.1, 0.2, 0.5]
    plt.yticks(ticks, [str(t) for t in ticks])
    plt.minorticks_off()
    plt.grid(alpha=0.3)
    plt.xlabel("training step")
    plt.ylabel("MSE loss ($\\epsilon$-prediction)")
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
