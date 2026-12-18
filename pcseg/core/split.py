"""Helper functions to split a labeled scene into train/test with a polygon shapefile."""

import numpy as np
import shapefile
import shapely
from shapely.affinity import translate
from shapely.geometry import Polygon, shape

from pcseg.core.labels import label_summary


def _as_polygon(geom):
    """Closed polylines to polygons, otherwise return as-is."""
    if geom.geom_type == "LineString" and geom.is_ring:
        return Polygon(geom.coords)
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    raise ValueError(f"Expected a Polygon or a closed polyline, got {geom.geom_type}")


def load_region(shp_path, offset_xy=None):
    """Union all polygons in a shapefile, optionally shifted world to local."""
    with shapefile.Reader(shp_path) as r:
        geoms = [_as_polygon(shape(s.__geo_interface__)) for s in r.shapes()]
    region = shapely.union_all(geoms)
    if offset_xy is not None:
        region = translate(region, xoff=-offset_xy[0], yoff=-offset_xy[1])
    shapely.prepare(region)  # speed up contains() queries
    return region


def inside_region(region, x, y):
    """Return a boolean array indicating which points are inside the region."""
    return shapely.contains_xy(region, x, y)


def tile_indices(x, y, tile_size, min_points=1000):
    """Group points into square XY tiles. Yields (name_suffix, index_array)."""
    ix = np.floor((x - x.min()) / tile_size).astype(np.int64)
    iy = np.floor((y - y.min()) / tile_size).astype(np.int64)
    ny = int(iy.max()) + 1
    key = ix * ny + iy
    order = np.argsort(key, kind="stable")
    keys, starts = np.unique(key[order], return_index=True)
    for k, idx, in zip(keys, np.split(order, starts[1:])):
        if len(idx) >= min_points:
            yield f"x{k // ny:02d}_y{k % ny:02d}", idx


def save_scene(scene_dir, arrays):
    """Save a Pointcept scene: one <key>.npy per array (coord, color, segment, ...)."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    for key, arr in arrays.items():
        np.save(scene_dir / f"{key}.npy", arr)


def save_pointcept_scene(scene_dir, pts, blank_color=False):
    """Save a labeled point cloud (structured array) as a Pointcept scene."""
    names = pts.dtype.names
    arrays = {"coord": np.column_stack([pts["x"], pts["y"], pts["z"]]).astype(np.float32)}
    if "red" in names:
        arrays["color"] = np.column_stack([pts["red"], pts["green"], pts["blue"]]).astype(np.uint8)
    if blank_color: # color encodes the class, or there is none (lidar)
        arrays["color"] = np.zeros((len(pts), 3), np.uint8)
    if "nx" in names:
        arrays["normal"] = np.column_stack([pts["nx"], pts["ny"], pts["nz"]]).astype(np.float32)
    arrays["segment"] = pts["label"].astype(np.int16)
    save_scene(scene_dir, arrays)


def save_splits(out, name, arrays, is_train, tile_size=None):
    """Save <out>/train (inside the train polygon) and <out>/test (the rest, tiled)."""
    for split, mask in (("train", is_train), ("test", ~is_train)):
        print(f"{split}:")
        label_summary(arrays["segment"][mask])
        sub = {k: v[mask] for k, v in arrays.items()}
        if split == "test" and tile_size:  # keep every splat: all of them are evaluated
            for suffix, idx in tile_indices(
                sub["coord"][:, 0], sub["coord"][:, 1], tile_size, min_points=1
            ):
                save_scene(
                    out / split / f"{name}_{split}_{suffix}",
                    {k: v[idx] for k, v in sub.items()},
                )
        else:
            save_scene(out / split / f"{name}_{split}", sub)
