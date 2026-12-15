"""Rectified multi-view stereo and voxel-welded triangle mesh from live keyframes."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from live.optimize import centre, optimize


def load(data):
    w, h = data['size']
    if not (96 <= w <= 640 and 96 <= h <= 640 and 2 <= len(data['frames']) <= 16):
        raise ValueError('Expect 2–16 frames, each dimension 96–640')
    fx, fy, x, y = data['K']
    K = np.array([[fx, 0, x], [0, fy, y], [0, 0, 1]], float)
    bounds = np.array(data['bounds'], float)
    if not (np.isfinite(K).all() and min(fx, fy)>0 and bounds.shape==(2, 3)
            and np.isfinite(bounds).all() and (bounds[1]>=bounds[0]).all()):
        raise ValueError('Invalid calibration or bounds')

    def pixels(s):
        return np.frombuffer(base64.b64decode(s, validate=True), np.uint8).reshape(h, w)
    frames, cameras = [], []
    for f in data['frames']:
        R, t = [np.asarray(f['T'][name], float) for name in ('R', 't')]
        if (R.shape != (3, 3) or not np.allclose(R@R.T, np.eye(3), atol=1e-4)
                or np.linalg.det(R)<0 or t.shape != (3,) or not np.isfinite(t).all() or t[2]<=0):
            raise ValueError('Invalid camera pose')
        frames.append((pixels(f['gray']), pixels(f['mask']) if f['mask'] else np.ones((h, w), 'uint8')))
        cameras.append((R, t))
    return K, frames, cameras, bounds


def stereo(K, A, B, left, right):
    Ra, ta = A
    Rb, tb = B
    dR = Rb@Ra.T
    dt = tb-dR@ta
    size = left[0].shape[::-1]
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K, None, K, None, size, dR, dt.reshape(3, 1), alpha=-1)
    axis = int(abs(P2[1, 3]) > abs(P2[0, 3]))
    flip = P2[axis, 3] > 0

    def remap(frame, R, P):
        mx, my = cv2.initUndistortRectifyMap(K, None, R, P, size, cv2.CV_32FC1)
        return (cv2.remap(frame[0], mx, my, cv2.INTER_LINEAR),
                cv2.remap(frame[1], mx, my, cv2.INTER_NEAREST))
    a, ma = remap(left, R1, P1)
    b, mb = remap(right, R2, P2)
    if axis:
        a, b, ma, mb = a.T, b.T, ma.T, mb.T
    if flip:
        a, b, ma, mb = [np.fliplr(z) for z in (a, b, ma, mb)]
    h, w = a.shape
    num = min(160, max(16, int(np.ceil(abs(P2[axis, 3]) / (ta[2]*.55) / 16))*16), (w//32)*16)
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num, blockSize=5, P1=200, P2=800,
                                     uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
                                     disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = matcher.compute(a, b).astype('f')/16
    reverse = np.fliplr(matcher.compute(np.fliplr(b), np.fliplr(a))).astype('f')/16
    v, u = np.indices(disp.shape)
    j = np.clip(np.rint(u-disp).astype(int), 0, w-1)
    keep = (disp > 2) & (u >= disp) & (ma > 0) & (mb[v, j] > 0) & (abs(reverse[v, j]-disp) <= 1)
    # Refine the SGBM integer neighbourhood with local normalized correlation.
    # Brightness changes between views should not shift the disparity peak.
    def mean(z):
        return cv2.boxFilter(z, -1, (7, 7))
    x = a.astype('f')
    y = b.astype('f')
    mx = mean(x)
    vx = np.maximum(0, mean(x*x)-mx*mx)

    def score(offset):
        patch = y[v, np.clip(j+offset, 0, w-1)]
        my = mean(patch)
        vy = np.maximum(0, mean(patch*patch)-my*my)
        return (mean(x*patch)-mx*my)/np.sqrt(1+vx*vy)

    low, mid, high = score(1), score(0), score(-1)
    keep &= (mid > .68) & (vx > 10)
    shift = np.clip((high-low)/(2*np.maximum(.001, 2*mid-low-high)), -.5, .5)
    disp = np.rint(disp)+shift
    if flip:
        disp, keep = -np.fliplr(disp), np.fliplr(keep)
    if axis:
        disp, keep = disp.T, keep.T
    xyz = cv2.reprojectImageTo3D(disp, Q)
    keep &= np.isfinite(xyz).all(2) & (xyz[:, :, 2] > 0)
    xyz[~keep] = 0
    return (xyz @ R1-ta) @ Ra, keep


def reconstruct(data):
    K, frames, cams, bounds = load(data)
    cams, report = optimize(K, frames, cams)
    voxel = max(.1, np.linalg.norm(bounds[1]-bounds[0])/240)
    samples, polygons = [], []
    # Bound peak memory for the global voxel sort. Sample larger scans on a grid.
    stride = max(1, int(np.ceil(np.sqrt(len(frames)*frames[0][0].size/900000))))
    for i, A in enumerate(cams):
        candidates = []
        for j in range(i+1, len(cams)):
            B = cams[j]
            delta = np.linalg.norm(centre(A)-centre(B))/A[1][2]
            if .035 < delta < .28 and A[0][2]@B[0][2] > .92:
                candidates.append((delta, j))
        if not candidates:
            continue
        _, j = max(candidates)
        xyz, keep = stereo(K, A, cams[j], frames[i], frames[j])
        xyz, keep = xyz[::stride, ::stride], keep[::stride, ::stride]
        keep &= ((xyz >= bounds[0]-6*voxel) & (xyz <= bounds[1]+6*voxel)).all(2)
        if keep.sum()<80:
            continue
        indices = np.full(keep.shape, -1, dtype=int)
        indices[keep] = np.arange(keep.sum())+sum(map(len, samples))
        samples.append(xyz[keep])
        a, b, c, d = indices[:-1, :-1], indices[1:, :-1], indices[1:, 1:], indices[:-1, 1:]
        for tri in [(a, b, c), (c, d, a)]:
            faces = np.stack(tri, axis=-1).reshape(-1, 3)
            polygons.append(faces[faces.min(1)>=0])
    if not samples:
        raise ValueError('No consistent stereo pairs. Capture more lateral parallax and texture.')
    pts = np.vstack(samples)
    _, idx, counts = np.unique(np.rint(pts/voxel).astype(int), axis=0, return_inverse=True, return_counts=True)
    points = np.column_stack([np.bincount(idx, weights=x)/counts for x in pts.T])
    triangles = idx[np.vstack(polygons)]
    faces = np.sort(triangles, axis=1)
    valid = (np.diff(faces, axis=1)>0).all(1)
    triangles = triangles[valid][np.unique(faces[valid], axis=0, return_index=True)[1]]
    corners = points[triangles]
    jumps = np.linalg.norm(corners-np.roll(corners, 1, axis=1), axis=2)
    triangles = triangles[jumps.max(1)<4*voxel]
    if not len(triangles):
        raise ValueError('No continuous surfaces')
    used, inverse = np.unique(triangles.ravel(), return_inverse=True)
    report.update(stride=stride, stereoPairs=len(samples), vertices=len(used), triangles=len(triangles), voxelMm=voxel)
    return points[used], inverse.reshape(-1, 3), report


def write_mesh(path, points, faces):
    with path.open('w') as f:
        print('ply\nformat ascii 1.0\ncomment CAD frame mm', file=f)
        print('element vertex', len(points), file=f)
        print('property float x\nproperty float y\nproperty float z', file=f)
        print('element face', len(faces), file=f)
        print('property list uchar int vertex_indices\nend_header', file=f)
        np.savetxt(f, points, fmt='%.5f')
        np.savetxt(f, faces, fmt='3 %d %d %d')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    points, faces, report = reconstruct(json.loads(args.capture.read_text()))
    write_mesh(args.output, points, faces)
    print(json.dumps(report, indent=2))
