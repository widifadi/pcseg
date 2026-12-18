"""Label a full-scene 3DGS from the GT and write it as Pointcept train/test scenes."""

import argparse
import shutil
from pathlib import Path

import yaml
from scipy.spatial import cKDTree

from pcseg.io.ply import open_ply
from pcseg.io.gaussians import gaussian_features
from pcseg.core.transfer import load_gt, load_offset, nearest_labels
from pcseg.core.split import inside_region, load_region, tile_indices, save_scene
from pcseg.core.labels import label_summary


def main():
    """Write <out_dir>/pointcept_3dgs_<source>/{train, test}/<scene>/<asset>.npy"""
    ap = argparse.ArgumentParser(description="3DGS PLY -> labeled Pointcept scenes.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument(
        "--source", required=True, help="key under gs: in the config (lfs, ps)"
    )
    ap.add_argument(
        "--max_dist", type=float, default=None, help="max distance to GT point"
    )
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)[args.dataset]
    gs_path = (cfg.get("gs") or {}).get(args.source)
    if gs_path is None:
        raise SystemExit(
            f"[{args.dataset}] no 3DGS for source '{args.source}' in {args.config}"
        )

    offset = load_offset(cfg["coordinate_shift"])
    clip = load_region(
        cfg["clip_shp"], offset[:2] if cfg.get("clip_in_world", False) else None
    )
    train = load_region(
        cfg["train_shp"], offset[:2] if cfg.get("shp_in_world", False) else None
    )

    gs = open_ply(gs_path)
    keep = inside_region(clip, gs["x"], gs["y"])
    print(
        f"[{args.dataset}] {args.source}: keep {keep.sum():,d} / {len(keep):,d} splats"
    )
    feats = gaussian_features(gs[keep])

    max_dist = args.max_dist if args.max_dist is not None else cfg["max_dist"]
    gt_xyz, gt_lab = load_gt(
        cfg["gt"], offset=offset if cfg.get("gt_in_world", False) else None
    )
    feats["segment"] = nearest_labels(cKDTree(gt_xyz), gt_lab, feats["coord"], max_dist)

    is_train = inside_region(train, feats["coord"][:, 0], feats["coord"][:, 1])
    out = Path(cfg["out_dir"]) / f"pointcept_3dgs_{args.source}"
    shutil.rmtree(out, ignore_errors=True)  # stale scenes would be loaded too
    tile = cfg.get("test_tile_size")

    for split, mask in (("train", is_train), ("test", ~is_train)):
        print(f"{split}:")
        label_summary(feats["segment"][mask])
        sub = {k: v[mask] for k, v in feats.items()}
        name = f"{args.dataset}_3dgs_{args.source}_{split}"
        if split == "test" and tile:  # keep every splat: all of them are evaluated
            for (
                suffix,
                idx,
            ) in tile_indices(
                sub["coord"][:, 0], sub["coord"][:, 1], tile, min_points=1
            ):
                save_scene(
                    out / split / f"{name}_{suffix}",
                    {k: v[idx] for k, v in sub.items()},
                )
        else:
            save_scene(out / split / name, sub)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
