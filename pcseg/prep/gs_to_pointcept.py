"""
Convert a 3DGS PLY into Pointcept test scenes
(coord, colour from SH DC, opacity) for inference.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import yaml

from pcseg.io.ply import open_ply
from pcseg.core.split import inside_region, load_region, tile_indices
from pcseg.core.transfer import load_offset

# 1 / (2*sqrt(pi)), degree-0 SH basis; rgb = 0.5 + SH_C0 * f_dc (3DGS sh_utils.py)
SH_C0 = 0.28209479177387814 


def main():
    """Write <out_dir>/pointcept_3dgs_<source>/test/<scene>/{coord, color, opacity, segment}.npy"""
    ap = argparse.ArgumentParser(
        description="3DGS PLY -> Pointcept scenes for inference."
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument(
        "--source", required=True, help="key under gs: in the config (saga, lfs, ps)"
    )
    ap.add_argument(
        "--min_opacity",
        type=float,
        default=0.0,
        help="drop splats below this sigmoid (opacity)",
    )
    ap.add_argument(
        "--no_color", action="store_true", help="write zero colour (colourless variant)"
    )
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)[args.dataset]

    gs_path = (cfg.get("gs") or {}).get(args.source)
    if gs_path is None:
        raise SystemExit(
            f"[{args.dataset}] no 3DGS for source '{args.source}' in {args.config}"
        )
    out = Path(cfg["out_dir"]) / f"pointcept_3dgs_{args.source}"
    gs = open_ply(gs_path)

    coord = np.column_stack([gs["x"], gs["y"], gs["z"]]).astype(np.float32)
    # kept raw (pre-sigmoid) like 3DGS PLYs, since the SAM3DGS metric applies the sigmoid itself
    opacity = np.asarray(gs["opacity"], np.float32)
    dc = np.column_stack([gs["f_dc_0"], gs["f_dc_1"], gs["f_dc_2"]])
    color = (np.clip(0.5 + SH_C0 * dc, 0, 1) * 255).round().astype(np.uint8)
    if args.no_color or cfg.get("blank_color", False):
        color[:] = 0

    offset_xy = (
        load_offset(cfg["coordinate_shift"])[:2]
        if cfg.get("clip_in_world", True)
        else None
    )
    keep = inside_region(
        load_region(cfg["clip_shp"], offset_xy), coord[:, 0], coord[:, 1]
    )
    keep &= 1 / (1 + np.exp(-opacity)) >= args.min_opacity
    print(f"[{args.dataset}] keep {keep.sum():,d} / {len(keep):,d} splats")
    coord, color, opacity = coord[keep], color[keep], opacity[keep]

    shutil.rmtree(out, ignore_errors=True)
    tile = cfg.get("test_tile_size", 50)
    for (
        suffix,
        idx,
    ) in tile_indices(
        coord[:, 0], coord[:, 1], tile, min_points=1
    ):  # keep every splat
        scene = out / "test" / f"{args.dataset}_3dgs_{suffix}"
        scene.mkdir(parents=True)
        np.save(scene / "coord.npy", coord[idx])
        np.save(scene / "color.npy", color[idx])
        np.save(scene / "opacity.npy", opacity[idx])
        np.save(scene / "segment.npy", np.full(len(idx), -1, np.int16))  # no labels
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
