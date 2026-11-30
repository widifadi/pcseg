# pcseg

Data preparation and result extraction for supervised 3D semantic segmentation experiments with
[Pointcept](https://github.com/Pointcept/Pointcept) (Point Transformer V3, Sonata).

pcseg does **not** train models. It turns labelled aerial point clouds into Pointcept scenes, and turns
Pointcept outputs (logs, predictions) back into tables and PLY files for inspection and evaluation.

It was written for one experiment: train point-cloud models per site, then run them on the 3D Gaussian
Splatting (3DGS) reconstruction of the same site, and compare them with 2D-mask-lifting segmentation
using the same voxel-based 3D metric.

## Classes

| id | class      |
|----|------------|
| 0  | ground     |
| 1  | building   |
| 2  | vegetation |
| 3  | water      |
| -1 | ignore (unlabelled, excluded from loss and metrics) |

## Install

```bash
conda create -n pcseg python=3.10
conda activate pcseg
pip install -e .
```
Pointcept needs its own environment, see the Pointcept README. `pcseg.tools.check_pointcept_env` is a
smoke test for that environment.

## Configuration

Every dataset is one entry in `configs/datasets.yaml` (gitignored, since it holds local paths):

```yaml
my_site:
  mode: transfer          # transfer: label a full scene from GT files | merge: use the GT points as the data
  full_scene: D:/data/my_site/full_scene.ply        # transfer only
  coordinate_shift: D:/data/my_site/coordinate_shift.json   # {"offset_vector": [x, y, z]}, local = world - offset
  out_dir: D:/data/pcseg/my_site
  max_dist: 0.15          # transfer only: max distance (m) to the nearest GT point, else label -1
  gt:                     # GT class files (local coordinates) -> class name
    D:/data/gt/my_site/ground.ply: ground
    D:/data/gt/my_site/roofs.ply: building
  gt_in_world: false      # true if the GT files are in world coordinates
  clip_shp: D:/data/gt/my_site/area.shp      # study area polygon
  clip_in_world: false
  train_shp: D:/data/pcseg/my_site/train_area.shp   # training polygon; everything else is test
  shp_in_world: false
  test_tile_size: 20      # m; test area is cut into square tiles (optional)
  blank_color: false      # true if colours encode the class (label leak), writes zero colour
  metric_classes: {ground: ground, building: roofs}   # pcseg class -> class name in the metric
```

## Workflow

All commands run from the repository root.

**1. Data preparation** (pcseg env)

```bash
python -m pcseg.tools.transfer_labels --dataset my_site    # -> <out_dir>/labeled_local.ply
python -m pcseg.tools.clean_labeled   --dataset my_site    # -> <out_dir>/labeled_clean.ply
python -m pcseg.tools.split_train     --dataset my_site    # -> <out_dir>/pointcept/{train,test}/<scene>/*.npy
python -m pcseg.tools.add_normals     --root <out_dir>/pointcept   # only if the data has no normals (e.g. LiDAR)
```
`clean_labeled` also accepts a manually corrected CloudCompare export (`--input`).
`split_train` deletes and rewrites `<out_dir>/pointcept`, so run `add_normals` again after it.

**2. Inspection** (optional)

```bash
python -m pcseg.tools.export_pointcept --root <out_dir>/pointcept --out <out_dir>/check_prep/ply_input
python -m pcseg.tools.export_pointcept --root <out_dir>/pointcept --result <exp>/result <exp>/train_eval/result --merge full.ply --out <out_dir>/check_prep/ply_pred
```
One PLY per scene (or per prediction, with `label` and `pred` fields), for CloudCompare.

**3. Training** (Pointcept env)

Pointcept configs live in the Pointcept repository: `configs/_base_/my_base_/` (runtime, model, and one
data file per dataset) and `configs/mydata/semseg-<model>-<dataset>.py`.
`scripts/train_all.bat` trains every model/dataset pair in turn and skips runs whose output folder already
exists in `Pointcept/exp/mydata/`.

**4. Results**

```bash
python -m pcseg.tools.extract_logs  --exp_root <Pointcept>/exp/mydata --out results/summary.csv
python -m pcseg.tools.export_metric --dataset my_site --result <exp>/result [<exp>/train_eval/result] --out results/metric/<model>_<site>
```
- `extract_logs` writes `<exp>/rounds.csv` (loss and per-class IoU per evaluation round) and one summary
  row per run with the final point-wise test IoU. `mIoU_present` averages only classes present in the test data.
- `export_metric` writes one PLY per class (`<metric class>.ply`) with the points predicted as that class.
  This is the input format of the voxel-based 3D segmentation metric used for the 3DGS comparison.
  Pass the training-scene predictions as well to cover the whole study area.

## Coordinates

GT files and all outputs are in **local** coordinates (`local = world - offset_vector`). Full scenes and
shapefiles may be in world coordinates; the `*_in_world` flags say which.
