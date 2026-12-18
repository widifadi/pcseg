"""Helper functions to transfer segmented point cloud to a full scene labeled point cloud"""

import json
import numpy as np
from scipy.spatial import cKDTree

from pcseg.io.ply import open_ply
from pcseg.core.labels import CLASS_TO_ID, IGNORE
from pcseg.core.split import inside_region

KEEP_FIELDS = ["red", "green", "blue", "nx", "ny", "nz"]


def load_offset(json_path):
    """store the offset of the scene from a json file"""
    with open(json_path, encoding="utf-8") as f:
        return np.asarray(json.load(f)["offset_vector"], dtype=np.float64)


def load_gt(gt_files, offset=None):
    """gt_files: {ply_path: class_name}. Returns xyz (N,3) float64 and labels (N,) int16.

    offset: subtract this (world -> local) if the GT files are in world coordinates.
    """
    xyz_all, lab_all = [], []
    for path, cls in gt_files.items():
        a = open_ply(path)
        xyz = np.column_stack([a["x"], a["y"], a["z"]]).astype(np.float64)
        if offset is not None:
            xyz -= offset
        xyz_all.append(xyz)
        lab_all.append(np.full(len(xyz), CLASS_TO_ID[cls], dtype=np.int16))
        print(f" GT {cls:<10}: {len(xyz):>11,d} {path}")
    return np.concatenate(xyz_all), np.concatenate(lab_all)


def nearest_labels(tree, gt_lab, xyz, max_dist):
    """Label of the nearest GT point within max_dist, else IGNORE."""
    dist, idx = tree.query(xyz, distance_upper_bound=max_dist, workers=-1)
    hit = np.isfinite(dist)
    lab = np.full(len(xyz), IGNORE, dtype=np.int16)
    lab[hit] = gt_lab[idx[hit]]
    return lab


def transfer_labels(
    full_path, offset, gt_xyz, gt_lab, max_dist, region, chunk=5_000_000
):
    """Shift full scene to local, clip to a region polygon, label by nearest GT point."""
    print(" building KD-Tree...")
    tree = cKDTree(gt_xyz)

    full = open_ply(full_path)
    fields = [f for f in KEEP_FIELDS if f in full.dtype.names]
    out_dtype = (
        [("x", "f8"), ("y", "f8"), ("z", "f8")]
        + [(f, full[f].dtype) for f in fields]
        + [("label", "i2")]
    )

    parts = []
    for start in range(0, len(full), chunk):
        block = np.asarray(full[start : start + chunk])
        xyz = (
            np.column_stack([block["x"], block["y"], block["z"]]).astype(np.float64)
            - offset
        )

        inside = inside_region(region, xyz[:, 0], xyz[:, 1])
        if inside.any():
            xyz, block = xyz[inside], block[inside]

            rec = np.empty(len(block), dtype=out_dtype)
            rec["x"], rec["y"], rec["z"] = xyz.T
            for f in fields:
                rec[f] = block[f]
            rec["label"] = nearest_labels(tree, gt_lab, xyz, max_dist)
            parts.append(rec)

        done = min(start + chunk, len(full))
        print(
            f" {done:>12,d}/{len(full):>12,d} read, kept {sum(len(p) for p in parts):,d}"
        )

    if not parts:
        raise ValueError(
            "No full-scene points inside the clip region - check clip_shp / clip_in_world."
        )
    return np.concatenate(parts)


def merge_gt(gt_files, region=None, offset=None):
    """Use the GT points themselves as the dataset: concatenate class files, add 'label'.

    offset: subtract this (world -> local) if the GT files are in world coordinates.
    Only fields present in *all* files are kept, so the arrays can be concatenated.
    """
    arrays = [(np.asarray(open_ply(p)), CLASS_TO_ID[c]) for p, c in gt_files.items()]
    common = [f for f in KEEP_FIELDS if all(f in a.dtype.names for a, _ in arrays)]
    out_dtype = (
        [("x", "f8"), ("y", "f8"), ("z", "f8")]
        + [(f, arrays[0][0][f].dtype) for f in common]
        + [("label", "i2")]
    )

    parts = []
    for a, lab in arrays:
        if offset is not None and a["x"].dtype == np.float32:
            print(
                " WARNING: world coords stored as float32 - sub-meter precision already lost"
            )
        xyz = np.column_stack([a["x"], a["y"], a["z"]]).astype(np.float64)
        if offset is not None:
            xyz -= offset

        rec = np.empty(len(a), dtype=out_dtype)
        rec["x"], rec["y"], rec["z"] = xyz.T
        for f in common:
            rec[f] = a[f]
        rec["label"] = lab
        parts.append(rec)
        print(f"GT label {lab}: {len(a):>11,d} points, fields kept: {common}")

    pts = np.concatenate(parts)
    if region is not None:
        pts = pts[inside_region(region, pts["x"], pts["y"])]
    return pts
