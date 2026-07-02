#!/usr/bin/env python3
import csv
import sys
from pathlib import Path


def usage():
    print(f"Usage: {sys.argv[0]} teps_by_scale.csv output.png", file=sys.stderr)


def main():
    if len(sys.argv) != 3:
        usage()
        return 2

    csv_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    rows = []
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] != "ok" or not row["median_teps"]:
                continue
            rows.append(
                {
                    "implementation": row["implementation"],
                    "scale": int(row["scale"]),
                    "median_teps": float(row["median_teps"]),
                }
            )

    if not rows:
        print("No successful rows to plot", file=sys.stderr)
        return 1

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; install it or use the CSV directly", file=sys.stderr)
        return 1

    series = {}
    for row in rows:
        series.setdefault(row["implementation"], []).append(row)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = {"cpu": "CPU reference", "gpu": "GPU NVSHMEM"}
    for impl in sorted(series):
        points = sorted(series[impl], key=lambda item: item["scale"])
        ax.plot(
            [item["scale"] for item in points],
            [item["median_teps"] for item in points],
            marker="o",
            linewidth=2,
            label=labels.get(impl, impl),
        )

    ax.set_xlabel("SCALE")
    ax.set_ylabel("BFS median TEPS")
    ax.set_title("Graph500 BFS: TEPS por SCALE")
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
