"""Merge SAM3DGS class models into one labeled training cloud (rout B, labels by construction)."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import yaml

from pcseg.core.labels import CLASS_TO_ID, label_summary
from pcseg.core.split import inside_region, load_region, save_scene
from pcseg.core.transfer import load_offset
from pcseg.io.gaussians import gaussian_features
from pcseg.io.ply import open_ply


def main():
    """Write <out_dir>/pointcept_sam3dgs_<source>[_op<min_opacity]/train/<scene>/<asset>.npy"""
    ap = argparse.ArgumentParser(
        description="SAM3DGS class models -> labeled Pointcept training scene."
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument(
        "--source", required=True, help="key under sam3dgs: in the config (lfs, ps)"
    )
    ap.add_argument(
        "--min_opacity",
        type=float,
        default=0.0,
        help="drop class-model splats below this sigmoid opacity (0 = B-raw, keep all)",
    )
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)[args.dataset]
    models = (cfg.get("sam3dgs") or {}).get(args.source)
    if models is None:
        raise SystemExit(
            f"[{args.dataset}] no SAM3DGS models for '{args.source}' in {args.config}"
        )

    offset = load_offset(cfg["coordinate_shift"])
    clip = load_region(
        cfg["clip_shp"], offset[:2] if cfg.get("clip_in_world", False) else None
    )
    train = load_region(
        cfg["train_shp"], offset[:2] if cfg.get("shp_in_world", False) else None
    )

    parts = []
    for cls, path in models.items():
        gs = open_ply(path)
        keep = inside_region(clip, gs["x"], gs["y"]) & inside_region(
            train, gs["x"], gs["y"]
        )
        feats = gaussian_features(gs[keep])
        opaque = feats["opacity"][:, 0] >= args.min_opacity
        feats = {k: v[opaque] for k, v in feats.items()}
        feats["segment"] = np.full(len(feats["coord"]), CLASS_TO_ID[cls], np.int16)
        print(
            f" {cls:<10}: {keep.sum():>11,d} in train area, {opaque.sum():>,d} kept {path}"
        )
        parts.append(feats)
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    tag = f"_op{args.min_opacity:g}" if args.min_opacity > 0 else ""
    out = Path(cfg["out_dir"]) / f"pointcept_sam3dgs_{args.source}{tag}"
    shutil.rmtree(out, ignore_errors=True)  # stale scenes would be loaded too
    print("train:")
    label_summary(merged["segment"])
    save_scene(
        out / "train" / f"{args.dataset}_sam3dgs_{args.source}{tag}_train", merged
    )
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
