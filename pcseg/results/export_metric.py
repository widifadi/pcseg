"""Export Pointcept predictions as one PLY per class, named for the SAM3DGS metric manifest."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from pcseg.io.ply import write_ply
from pcseg.core.labels import CLASS_TO_ID


def collect(root, result_dirs):
    """Concatenate coord (+opacity) and pred of every *_pred.npy found in result_dirs."""
    coords, preds, opas = [], [], []
    for res in result_dirs:
        for f in sorted(Path(res).glob("*_pred.npy")):
            name = f.name.removesuffix("_pred.npy")
            scene = next(root.glob(f"*/{name}"), None)  # scene can be in any split
            if scene is None:
                print(f" skip {f.name}: no scene '{name}' in {root}")
                continue
            coords.append(np.load(scene / "coord.npy"))
            preds.append(np.load(f))
            if (
                scene / "opacity.npy"
            ).exists():  # 3DGS scenes keep opacity for the metric filter
                opas.append(np.load(scene / "opacity.npy").ravel())
            print(f"{scene.parent.name}/{name}: {len(preds[-1]):,d} pts")
    opa = np.concatenate(opas) if len(opas) == len(coords) else None
    return np.concatenate(coords), np.concatenate(preds), opa


def main():
    """Write <out>/<metric class>.ply with the points predicted as that class."""
    ap = argparse.ArgumentParser(
        description="Pointcept predictions -> one PLY per class."
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument(
        "--root",
        default=None,
        help="pointcept scene folder (default: <out_dir>/pointcept)",
    )
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--result", required=True, nargs="+", help="one or more exp/.../result folders")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)[args.dataset]
    root = Path(args.root or Path(cfg["out_dir"]) / "pointcept")
    names = cfg["metric_classes"]  # pcseg class -> class name in the SAM3DGS manifest

    coord, pred, opa = collect(root, args.result)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cls, metric_name in names.items():
        m = pred == CLASS_TO_ID[cls]
        fields = [("x", "f4"), ("y", "f4"), ("z", "f4")]
        if opa is not None:
            fields.append(("opacity", "f4"))
        arr = np.empty(int(m.sum()), dtype=fields)
        arr["x"], arr["y"], arr["z"] = coord[m].T
        if opa is not None:
            o = np.clip(opa[m], 1e-6, 1 - 1e-6)
            # back to the stored logit; metric-3d applies the sigmoid
            arr["opacity"] = np.log(o / (1 - o))
        write_ply(out / f"{metric_name}.ply", arr)
        print(f"{out / metric_name}.ply ({len(arr):,d} pts, {cls})")


if __name__ == "__main__":
    main()
