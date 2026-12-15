"""Confusion matrix and per-scene breakdown of Pointcept predictions against the scene labels."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from pcseg.core.labels import CLASSES


def data_root(exp):
    """Read data_root from the config.py that Pointcept saved in the exp folder."""
    m = re.search(
        r"^data_root = '(.+)'", (exp / "config.py").read_text(encoding="utf-8"), re.M
    )
    return Path(m[1])


def plot_confusion(cm, title, path):
    """Save a confusion matrix as PNG: color = % of GT row (recall), text = % and point count."""
    keep = cm.sum(1) + cm.sum(0) > 0  # drop classes absent from both GT and pred
    cm, names = cm[keep][:, keep], [c for c, k in zip(CLASSES, keep) if k]
    pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)

    fig = Figure(figsize=(1.3 * len(names) + 2, 1.1 * len(names) + 1.5))
    ax = fig.add_subplot()
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j,
                i,
                f"{pct[i, j]:.1f}%\n{cm[i, j]:,d}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if pct[i, j] > 60 else "#1a1a1a",
            )
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% of ground-truth class")
    fig.savefig(path, dpi=200, bbox_inches="tight")


def main():
    """Write <exp>/confusion.csv (rows = GT, cols = pred) and <exp>/per_scene.csv."""
    ap = argparse.ArgumentParser(
        description="Confusion matrix of Pointcept predictions."
    )
    ap.add_argument(
        "--exp", required=True, nargs="+", help="one or more Pointcept exp folders"
    )
    ap.add_argument("--split", default="test", help="split the predictions belong to")
    args = ap.parse_args()

    k = len(CLASSES)
    for exp in map(Path, args.exp):
        root = data_root(exp) / args.split
        cm, rows = np.zeros((k, k), np.int64), []
        for f in sorted((exp / "result").glob("*_pred.npy")):
            name = f.name.removesuffix("_pred.npy")
            gt, pred = np.load(root / name / "segment.npy"), np.load(f)
            m = gt >= 0  # ignore -1
            scene_cm = np.bincount(gt[m] * k + pred[m], minlength=k * k).reshape(k, k)
            cm += scene_cm
            rows.append(
                {
                    "scene": name,
                    "points": int(m.sum()),
                    "acc": scene_cm.trace() / max(m.sum(), 1),
                }
                | {f"gt_{c}": int(scene_cm[i].sum()) for i, c in enumerate(CLASSES)}
                | {
                    f"pred_{c}": int(scene_cm[:, i].sum())
                    for i, c in enumerate(CLASSES)
                }
            )

        with open(exp / "confusion.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["gt \\ pred", *CLASSES])
            w.writerows([c, *cm[i]] for i, c in enumerate(CLASSES))
        with open(exp / "per_scene.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        plot_confusion(
            cm, f"{exp.name} ({args.split}, {len(rows)} scenes)", exp / "confusion.png"
        )

        print(f"== {exp.name} ({len(rows)} scenes) rows = GT, cols = pred")
        print(f"{'':>11}" + "".join(f"{c:>12}" for c in CLASSES))
        for i, c in enumerate(CLASSES):
            print(f"{c:>11}" + "".join(f"{v:>12,d}" for v in cm[i]))


if __name__ == "__main__":
    main()
