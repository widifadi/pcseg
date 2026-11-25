"""PLY read/write helpers built on plyfile."""

import numpy as np
from plyfile import PlyData, PlyElement

LABEL_FIELDS = ("x", "y", "z", "red", "green", "blue", "nx", "ny", "nz")


def open_ply(path):
    """Memory-map the vertex element of a PLY as a structured array."""
    return PlyData.read(path, mmap=True)["vertex"].data


def open_labeled_ply(path):
    """Read a labeled PLY as a clean array with an int16 'label' field.

    Accepts created output ('label') and CloudCompare exports ('scalar_Label', float);
    extra fields such as 'scalar_Original_cloud_index' are dropped.
    """
    raw = open_ply(path)
    names = raw.dtype.names
    src = next((n for n in names if n.lower() in ("label", "scalar_label")), None)
    if src not in names:
        raise ValueError(f"No 'label' or 'scalar_Label' field in {path}: {names}")

    keep = [n for n in LABEL_FIELDS if n in names]
    pts = np.empty(
        len(raw), dtype=[(n, raw[n].dtype) for n in keep] + [("label", "i2")]
    )
    for n in keep:
        pts[n] = raw[n]
    pts["label"] = np.rint(raw[src]).astype(np.int16)
    return pts


def write_ply(path, arr):
    """Write a structured array as a binary little-endian PLY (opens in CloudCompare)."""
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(path)
