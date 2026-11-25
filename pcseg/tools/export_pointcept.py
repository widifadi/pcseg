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
    ap = argparse.ArgumentParser(description="Convert Pointcept scenes/predictions to PLY.")
    ap.add_argument("--root", required=True, help="pointcept folder with train/val/test")
    ap.add_argument("--result", default=None, help="exp/.../result with *_pred.npy (optional)")
    ap.add_argument("--split", default="test", help="split the predictions belong to")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    if args.result:  # outputs: one PLY per prediction, with label + pred
        jobs = [
            (root / args.split / f.name.removesuffix("_pred.npy"), f, out / f"{f.stem}.ply")
            for f in sorted(Path(args.result).glob("*_pred.npy"))
        ]
    else:  # inputs: one PLY per scene folder, in every split
        jobs = [
            (d, None, out / split / f"{d.name}.ply")
            for split in ("train", "val", "test") if (root / split).is_dir()
            for d in sorted(p for p in (root / split).iterdir() if p.is_dir())
        ]

    for scene_dir, pred_file, ply in jobs:
        arr = scene_to_array(scene_dir, pred_file)
        ply.parent.mkdir(parents=True, exist_ok=True)
        write_ply(ply, arr)
        print(f"{ply}  ({len(arr):,d} pts)")


if __name__ == "__main__":
    main()
