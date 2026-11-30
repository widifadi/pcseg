"""Convert Pointcept scene folders (and optionally their *_pred.npy) to one PLY each."""

import argparse
from pathlib import Path

import numpy as np

from pcseg.io_ply import write_ply


def scene_to_array(scene_dir, pred_file=None):
    """Read coord/color/normal/segment(.npy) of one scene (+ pred) as a structured array."""
    coord = np.load(scene_dir / "coord.npy")
    fields = {"x": coord[:, 0], "y": coord[:, 1], "z": coord[:, 2]}
    if (scene_dir / "color.npy").exists():
        color = np.load(scene_dir / "color.npy")
        fields.update(red=color[:, 0], green=color[:, 1], blue=color[:, 2])
    if (scene_dir / "normal.npy").exists():
        normal = np.load(scene_dir / "normal.npy")
        fields.update(nx=normal[:, 0], ny=normal[:, 1], nz=normal[:, 2])
    fields["label"] = np.load(scene_dir / "segment.npy").astype(np.int16)
    if pred_file is not None:
        fields["pred"] = np.load(pred_file).astype(np.int16)

    arr = np.empty(len(coord), dtype=[(k, v.dtype) for k, v in fields.items()])
    for k, v in fields.items():
        arr[k] = v
    return arr


def main():
    """Write <out>/<split>/<scene>.ply per input scene, or <out>/<scene>_pred.ply per prediction."""
    ap = argparse.ArgumentParser(
        description="Convert Pointcept scenes/predictions to PLY."
    )
    ap.add_argument(
        "--root", required=True, help="pointcept folder with train/val/test"
    )
    ap.add_argument(
        "--result",
        default=None,
        nargs="+",
        help="exp/.../result with *_pred.npy (optional)",
    )
    ap.add_argument(
        "--merge",
        default=None,
        help="write all predictions into one PLY instead of one per scene",
    )
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    if args.result:  # outputs: one PLY per prediction, with label + pred
        jobs = [
            (
                next(root.glob(f"*/{f.name.removesuffix('_pred.npy')}")),
                f,
                out / f"{f.stem}.ply",
            )
            for res in args.result
            for f in sorted(Path(res).glob("*_pred.npy"))
        ]
    else:  # inputs: one PLY per scene folder, in every split
        jobs = [
            (d, None, out / split / f"{d.name}.ply")
            for split in ("train", "val", "test")
            if (root / split).is_dir()
            for d in sorted(p for p in (root / split).iterdir() if p.is_dir())
        ]

    if args.merge:
        arr = np.concatenate([scene_to_array(s, p) for s, p, _ in jobs])
        out.mkdir(parents=True, exist_ok=True)
        write_ply(out / args.merge, arr)
        print(f"{out / args.merge} ({len(arr):,d} pts from {len(jobs)} scenes)")
        return

    for scene_dir, pred_file, ply in jobs:
        arr = scene_to_array(scene_dir, pred_file)
        ply.parent.mkdir(parents=True, exist_ok=True)
        write_ply(ply, arr)
        print(f"{ply}  ({len(arr):,d} pts)")


if __name__ == "__main__":
    main()
