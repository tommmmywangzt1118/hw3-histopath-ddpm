"""Plot the training loss curve from runs/<name>/loss.csv."""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smooth", type=int, default=20, help="moving-average window (log points)")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv)))
    steps = [int(r["step"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    k = args.smooth
    smooth = [sum(loss[max(0, i - k + 1):i + 1]) / len(loss[max(0, i - k + 1):i + 1]) for i in range(len(loss))]
    plt.figure(figsize=(4.5, 3))
    plt.plot(steps, loss, alpha=0.3, lw=0.8, label="per 100 steps")
    plt.plot(steps, smooth, lw=1.5, label=f"moving avg ({k})")
    plt.yscale("log")
    plt.xlabel("training step")
    plt.ylabel("MSE loss ($\\epsilon$-prediction)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
