#!/usr/bin/env python3
from pathlib import Path

import cv2
import numpy as np


PATHS = [
    "datasets/heart_split 2/train/normal717/_00663/1.2.826.0.1.3680043.2.461.15751706.1662991023.jpg",
    "datasets/heart_split 2/train/simple718/=00029/1.2.826.0.1.3680043.2.461.14238583.623462471.jpg",
]


def summarize(path: str) -> None:
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(path)
    height, width = gray.shape
    print(f"\n{path} {width}x{height}")
    for start, stop in ((0.15, 0.40), (0.40, 0.60), (0.60, 0.88)):
        band = gray[
            int(height * start) : int(height * stop),
            int(width * 0.10) : int(width * 0.76),
        ]
        edges = cv2.Canny(band, 45, 135)
        print(
            f"  {start:.2f}-{stop:.2f}",
            f"mean={band.mean():.4f}",
            f"std={band.std():.4f}",
            f"occ10={np.mean(band > 10):.4f}",
            f"occ30={np.mean(band > 30):.4f}",
            f"edges={np.mean(edges > 0):.4f}",
        )

    row_occ = np.mean(gray[:, int(width * 0.1) : int(width * 0.76)] > 10, axis=1)
    row_edges = np.mean(
        cv2.Canny(gray[:, int(width * 0.1) : int(width * 0.76)], 45, 135) > 0,
        axis=1,
    )
    for start, stop in ((0.45, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 0.88)):
        sl = slice(int(height * start), int(height * stop))
        print(
            f"  rows {start:.2f}-{stop:.2f}",
            f"occ_mean={row_occ[sl].mean():.4f}",
            f"occ_min={row_occ[sl].min():.4f}",
            f"edge_mean={row_edges[sl].mean():.4f}",
            f"edge_max={row_edges[sl].max():.4f}",
        )


def main() -> None:
    for path in PATHS:
        summarize(path)


if __name__ == "__main__":
    main()
