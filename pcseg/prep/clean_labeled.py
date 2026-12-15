"""Normalized a labeled PLY (e.g. from CloudCompare) to a clean format with int16 'label' field."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from pcseg.io.ply import open_labeled_ply, write_ply
from pcseg.core.labels import CLASSES, IGNORE, label_summary


def main():
    """Rename/cast fields, drop extras, validate labels, and save labeled_clean.ply."""
    ap = argparse.ArgumentParser(description="Normalize a labeled PLY for split_train.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument(
        "--input",
        default="labeled_local.ply",
        help="input PLY (CloudCompare export or created output)",
    )
    ap.add_argument("--output", default="labeled_clean.ply")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)[args.dataset]
    out_dir = Path(cfg["out_dir"])

    pts = open_labeled_ply(out_dir / args.input)

    valid = np.isin(pts["label"], [IGNORE, *range(len(CLASSES))])
    if not valid.all():
        bad = np.unique(pts["label"][~valid])
        raise ValueError(f"Unexpected label values {bad} in {args.input}")

    # Canonical dtypes: CloudCompare may save coordinates as float32
    dtype = [
        (n, "f8" if n in ("x", "y", "z") else pts[n].dtype) for n in pts.dtype.names
    ]
    clean = np.empty(len(pts), dtype=dtype)
    for n in pts.dtype.names:
        clean[n] = pts[n]

    print(f"[{args.dataset}] {args.input} -> {args.output}")
    label_summary(clean["label"])
    write_ply(out_dir / args.output, clean)


if __name__ == "__main__":
    main()
