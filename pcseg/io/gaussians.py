"""Read 3DGS PLY attributes as Pointcept assets (raw parameters, see CLAUDE.md)."""

import numpy as np

# 1 / (2*sqrt(pi)), degree-0 SH basis; rgb = 0.5 + SH_C0 * f_dc (3DGS sh_utils.py)
SH_C0 = 0.28209479177387814


def _stack(gs, keys):
    """Columns of a structured array as one (N, len(keys)) float32 array."""
    return np.column_stack([gs[k] for k in keys]).astype(np.float32)


def gaussian_features(gs):
    """Split a 3DGS vertex array into Pointcept assets.

    coord (N, 3); color (N, 3) uint8 from SH DC (= SH0); opacity (N, 1) after sigmoid;
    rotation (N, 4) unit quaternions w, x, y, z; scale (N, 3) log-scale as stored;
    sh_rest (N, 45) SH degree 1-3, channel-major (R 15, G 15, B 15) as stored.
    """
    n_rest = sum(n.startswith("f_rest_") for n in gs.dtype.names)
    rot = _stack(gs, [f"rot_{i}" for i in range(4)])
    dc = _stack(gs, ["f_dc_0", "f_dc_1", "f_dc_2"])
    return {
        "coord": _stack(gs, ["x", "y", "z"]),
        "color": (np.clip(0.5 + SH_C0 * dc, 0, 1) * 255).round().astype(np.uint8),
        "opacity": 1 / (1 + np.exp(-_stack(gs, ["opacity"]))),
        "rotation": rot / np.linalg.norm(rot, axis=1, keepdims=True),
        "scale": _stack(gs, ["scale_0", "scale_1", "scale_2"]),
        "sh_rest": _stack(gs, [f"f_rest_{i}" for i in range(n_rest)]),
    }
