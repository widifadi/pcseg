"""Main function to split the dataset for training and validation."""

import argparse
from pathlib import Path

import shutil
import numpy as np
import yaml

from pcseg.io.ply import open_ply
from pcseg.core.labels import CLASSES, label_summary
from pcseg.core.split import inside_region, load_region, tile_indices, save_pointcept_scene
from pcseg.core.transfer import load_offset


def main():
    """Split the dataset into training and validation sets based on a polygon shapefile."""
    ap = argparse.ArgumentParser(
        description="Split a labeled scene into train/test with a polygon shapefile."
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument(
        "--labeled", default="labeled_clean.ply", help="labeled PLY inside out_dir"
    )
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)[args.dataset]
    out_dir = Path(cfg["out_dir"])

    pts = np.asarray(open_ply(out_dir / args.labeled))
    offset_xy = (
        load_offset(cfg["coordinate_shift"])[:2]
        if cfg.get("shp_in_world", True)
        else None
    )
    region = load_region(cfg["train_shp"], offset_xy)

    is_train = inside_region(region, pts["x"], pts["y"])
    print(
        f"[{args.dataset}] train = {is_train.sum():,d} / {len(pts):,d} ({100 * is_train.mean():.1f}%)"
    )

    present = set(np.unique(pts["label"])) - {-1}
    missing = [CLASSES[c] for c in present if not np.any(pts["label"][is_train] == c)]
    if missing:
        print(f" WARNING: train area has no points of {missing} - adjust the polygon")

    pc_dir = out_dir / "pointcept"
    shutil.rmtree(pc_dir, ignore_errors=True)  # stale scenes would be loaded too
    tile = cfg.get("test_tile_size")

    blank_color = cfg.get("blank_color", False)

    for split, mask in (("train", is_train), ("test", ~is_train)):
        print(f"{split}:")
        label_summary(pts["label"][mask])
        sub = pts[mask]
        if split == "test" and tile:
            for (
                suffix,
                idx,
            ) in tile_indices(sub["x"], sub["y"], tile):
                save_pointcept_scene(
                    pc_dir / split / f"{args.dataset}_{split}_{suffix}",
                    sub[idx],
                    blank_color=blank_color,
                )
        else:
            save_pointcept_scene(
                pc_dir / split / f"{args.dataset}_{split}",
                pts[mask],
                blank_color=blank_color,
            )
    print(f"saved -> {pc_dir}")


if __name__ == "__main__":
    main()
