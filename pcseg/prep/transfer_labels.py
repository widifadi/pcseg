"""Main function to transfer labels from GT to full scene."""

import argparse
from pathlib import Path

import yaml

from pcseg.io.ply import write_ply
from pcseg.core.labels import label_summary
from pcseg.core.transfer import load_gt, load_offset, transfer_labels, merge_gt
from pcseg.core.split import load_region


def main():
    """Transfer labels from ground-truth files into a full-scene point cloud."""
    ap = argparse.ArgumentParser(
        description="Shift, clip, and label a full-scene point cloud from GT class files."
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument(
        "--mode",
        choices=["transfer", "merge"],
        default=None,
        help="override config 'mode' (default: transfer)",
    )
    ap.add_argument(
        "--max_dist", type=float, default=None, help="max distance to GT point"
    )
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)[args.dataset]
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    offset = load_offset(cfg["coordinate_shift"])
    print(f"[{args.dataset}] offset={offset}")

    clip_offset = offset[:2] if cfg.get("clip_in_world", False) else None
    region = load_region(cfg["clip_shp"], offset_xy=clip_offset)
    gt_offset = offset if cfg.get("gt_in_world", False) else None

    mode = args.mode or cfg.get("mode", "transfer")
    print(f"[{args.dataset}] mode={mode}")

    if mode == "merge":
        pts = merge_gt(cfg["gt"], region, offset=gt_offset)
    else:
        max_dist = args.max_dist if args.max_dist is not None else cfg["max_dist"]
        print(f"[{args.dataset}] max_dist={max_dist}")
        gt_xyz, gt_lab = load_gt(cfg["gt"], offset=gt_offset)
        pts = transfer_labels(
            cfg["full_scene"],
            offset,
            gt_xyz,
            gt_lab,
            max_dist=max_dist,
            region=region,
        )

    print("label distribution:")
    label_summary(pts["label"])

    out_path = out_dir / "labeled_local.ply"
    write_ply(out_path, pts)
    print(f"saved {len(pts):,d} points to {out_path}")


if __name__ == "__main__":
    main()
