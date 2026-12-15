"""Estimate a pinhole camera and five distortion coefficients from checkerboard views."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def estimate(size, grid, spacing, observations):
    if len(observations) < 12 or spacing <= 0:
        raise ValueError('Need 12+ complete views and positive square size')
    board = np.zeros((grid[0]*grid[1], 3), np.float32)
    board[:, :2] = np.mgrid[:grid[0], :grid[1]].T.reshape(-1, 2) * spacing
    rms, K, D, _, _ = cv2.calibrateCamera([board]*len(observations), observations, size, None, None)
    if not np.isfinite(rms) or rms > 1.0 or not np.isfinite(D).all():
        raise ValueError(f'Calibration RMS {rms:.2f} px. Check board and lens.')
    return dict(size=size, K=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                distortion=D.flatten().tolist(), calibrationRms=rms, pairs=[])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cols', type=int)
    parser.add_argument('rows', type=int)
    parser.add_argument('square_mm', type=float)
    parser.add_argument('output', type=Path)
    parser.add_argument('frames', nargs='+')
    args = parser.parse_args()
    grid = args.cols, args.rows
    observations = []
    size = None
    for file in args.frames:
        image = cv2.imread(file, 0)
        if image is None:
            raise ValueError(f'Cannot read {file}')
        size = size or image.shape[::-1]
        if image.shape[::-1] != size:
            raise ValueError('Inconsistent image size')
        ok, corners = cv2.findChessboardCornersSB(image, grid)
        if ok:
            observations.append(corners)
    data = estimate(size, grid, args.square_mm, observations)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False))
    print(f"{len(observations)} views, {data['calibrationRms']:.3f} px RMS")
