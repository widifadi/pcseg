"""Labeling helper functions for point cloud segmentation data preparation."""

import numpy as np

CLASSES = ["ground", "building", "vegetation", "water"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
IGNORE = -1  # label for points that should be ignored during training

def label_summary(labels):
    """Return a summary of the number of points in each class."""
    n = len(labels)
    if n == 0:
        print(" (no points)")
        return
    for i, name in enumerate(CLASSES):
        k = int(np.count_nonzero(labels == i))
        print(f" {name:<10}: {k:>12,d} ({100 * k / n:>5.1f}%)")
    k = int(np.count_nonzero(labels == IGNORE))
    print(f" {'ignore':<10}: {k:>12,d} ({100 * k / n:>5.1f}%)")
