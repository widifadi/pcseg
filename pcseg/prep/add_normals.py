"""Estimate normal.npy for Pointcept scene folders that don't have one (e.g. lidar)."""

import argparse
import time
from pathlib import Path

import numpy as np
import open3d as o3d


def estimate_normals(coord, radius, max_nn):
    """PCA normals from a hybrid radius/kNN neigbourhood, flipped to point up (+z)."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coord.astype(np.float64)))
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    pcd.orient_normals_to_align_with_direction(
        np.array([0.0, 0.0, 1.0])
    )  # aerial: sky is up
    return np.asarray(pcd.normals, dtype=np.float32)


def main():
    """Write normal.npy into every <root>/<split>/<scene> that lacks one."""
    ap = argparse.ArgumentParser(description="Add normal.npy to Pointcept scenes.")
    ap.add_argument(
        "--root", required=True, help="pointcept folder with train/val/test"
    )
    ap.add_argument(
        "--radius",
        type=float,
        default=1.0,
        help="neigbourhood radius (m); >= lidar scan-line spacing",
    )
    ap.add_argument(
        "--max_nn", type=int, default=50, help="max neighbourhood per point"
    )
    ap.add_argument(
        "--overwrite", action="store_true", help="recompute existing normals"
    )
    args = ap.parse_args()

    for scene in sorted(Path(args.root).glob("*/*")):
        if not (scene / "coord.npy").exists():
            continue
        if (scene / "normal.npy").exists() and not args.overwrite:
            print(f"skip {scene.parent.name}/{scene.name} (has normal.npy)")
            continue
        t = time.time()
        coord = np.load(scene / "coord.npy")
        normal = estimate_normals(coord, args.radius, args.max_nn)
        np.save(scene / "normal.npy", normal)
        print(
            f"{scene.parent.name}/{scene.name}: {len(coord):,d} pts, {time.time() - t:.1f}s"
        )


if __name__ == "__main__":
    main()
