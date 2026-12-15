"""Build a local inspection pack from calibrated reference imagery and OBJ geometry."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np


def mesh(path):
    vertices, faces = [], []
    for line in Path(path).read_text().splitlines():
        fields = line.partition('#')[0].split()
        if not fields:
            continue
        if fields[0] == 'v':
            vertices.append(list(map(float, fields[1:4])))
        if fields[0] == 'f':
            ids = [int(x.split('/')[0]) for x in fields[1:]]
            if len(ids) != 3 or min(ids) <= 0:
                raise ValueError('Triangulate OBJ with positive indices first')
            faces.append([x - 1 for x in ids])
    if len(vertices) > 75000 or not faces or len(faces) > 25000 or np.max(faces) >= len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('Invalid mesh or >25k triangles')
    return np.array(vertices, float), faces


def surface_depth(vertices, faces, K, R, t, size):
    """Perspective-correct z-buffer. Zero represents background."""
    xyz = vertices @ R.T + t
    if xyz[:, 2].min() <= 0:
        raise ValueError('Mesh crosses camera plane')
    uvz = xyz @ K.T
    uv = uvz[:, :2] / uvz[:, 2:]
    w, h = size
    depth = np.full((h, w), np.inf, np.float32)
    for face in faces:
        pts = uv[face]
        x, y = np.maximum(0, np.floor(pts.min(0)).astype(int))
        right, bottom = np.minimum(size, np.ceil(pts.max(0)).astype(int) + 1)
        if x >= right or y >= bottom:
            continue
        matrix = np.vstack([pts.T, np.ones(3)])
        if abs(np.linalg.det(matrix)) < 1e-7:
            continue
        v, u = np.mgrid[y:bottom, x:right]
        bary = np.linalg.inv(matrix) @ np.array([u, v, np.ones_like(u)]).reshape(3, -1)
        inside = (bary >= -1e-7).all(0)
        z = np.full(inside.shape, np.inf)
        z[inside] = 1 / ((1 / xyz[face, 2]) @ bary[:, inside])
        window = depth[y:bottom, x:right]
        np.minimum(window, z.reshape(window.shape), out=window)
    depth[~np.isfinite(depth)] = 0
    return depth


def train(images):
    # Balanced histogram classifier. Learn chromaticity likelihoods and quantize posteriors.
    counts = np.zeros((2, 64, 64))
    for photo, label in images:
        rgb = cv2.cvtColor(cv2.imread(photo), cv2.COLOR_BGR2RGB).astype(float)
        mask = cv2.imread(label, 0)
        if mask is None or mask.shape != rgb.shape[:2]:
            raise ValueError('Mask and training photo sizes differ')
        r, g = (rgb * 64 / (1 + rgb.sum(2, keepdims=True))).astype(int).transpose(2, 0, 1)[:2]
        np.add.at(counts, ((mask > 127).astype(int), r, g), 1)
    if counts.sum((1, 2)).min() < 100:
        raise ValueError('Label foreground and background')
    bg, fg = [cv2.GaussianBlur(row / row.sum(), (13, 13), 2.5) for row in counts]
    return np.rint(255 * fg / (fg + bg + 1e-6)).astype('uint8').flatten().tolist()


def build(config, obj, image, training, datum_obj=None):
    photo = cv2.imread(image, 0)
    if photo is None:
        raise ValueError('Cannot read reference')
    h, w = photo.shape
    fx, fy, cx, cy = config['K']
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    if tuple(config.get('size', (w, h))) != (w, h) or min(fx, fy) <= 0:
        raise ValueError('Reference must match camera calibration')
    distortion = np.array(config.get('distortion', [0.]*5), float)
    if distortion.shape != (5,) or not np.isfinite(distortion).all():
        raise ValueError('Expected k1,k2,p1,p2,k3')
    points = np.array(config['pairs'], float)
    if len(points) < 9 or points.shape[1] != 5 or not np.isfinite(points).all():
        raise ValueError('Use at least nine [X,Y,Z,u,v] rows')
    xyz, uv = points[:, :3].copy(), points[:, 3:].copy()
    uv = cv2.undistortPoints(uv[:, None, :], K, distortion, P=K).reshape(-1, 2)
    photo = cv2.undistort(photo, K, distortion)
    ok, rv, t, ids = cv2.solvePnPRansac(xyz, uv, K, None, reprojectionError=3.)
    if not ok or len(ids) < max(8, .75 * len(points)):
        raise ValueError('Poor datum consensus')
    idx = ids.ravel()
    rv, t = cv2.solvePnPRefineLM(xyz[idx], uv[idx], K, None, rv, t)
    err = cv2.projectPoints(xyz[idx], rv, t, K, None)[0].reshape(-1, 2) - uv[idx]
    rms = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
    if rms > 2:
        raise ValueError('Reference residual exceeds 2 px')
    R = cv2.Rodrigues(rv)[0]
    vertices, faces = mesh(obj)
    scale = min(1., 640 / max(w, h))
    size = (round(w * scale), round(h * scale))
    K[:2] *= scale
    photo = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
    depth = surface_depth(vertices, faces, K, R, t.ravel(), size)
    if datum_obj:
        fixture = surface_depth(*mesh(datum_obj), K, R, t.ravel(), size)
        depth = np.where((fixture > 0) & ((depth == 0) | (fixture < depth)), fixture, depth)
    return dict(version=1, distortion=distortion.tolist(), size=size, K=[v * scale for v in config['K']],
                T=dict(R=R.tolist(), t=t.ravel().tolist()), rms=rms,
                vertices=vertices.tolist(), faces=faces,
                gray=base64.b64encode(photo).decode(),
                depth=base64.b64encode(depth.astype('<f4')).decode(),
                lut=train(training) if training else None)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('config', 'obj', 'image', 'output'):
        p.add_argument(arg)
    p.add_argument('--train', nargs=2, action='append', metavar=('PHOTO', 'MASK'))
    p.add_argument('--view', action='append', nargs=2, default=[], metavar=('CONFIG', 'PHOTO'))
    p.add_argument('--datum-obj', help='Rigid textured fixture registered in the same coordinates')
    args = p.parse_args()
    data = build(json.loads(Path(args.config).read_text()), args.obj, args.image, args.train, args.datum_obj)
    if len(args.view) > 5:
        p.error('Use at most six views')
    data['views'] = []
    for config, photo in args.view:
        other = build(json.loads(Path(config).read_text()), args.obj, photo, None, args.datum_obj)
        if any(data[k] != other[k] for k in ('size', 'K', 'distortion')):
            p.error('All views must use the same lens and resolution')
        data['views'].append({k: other[k] for k in ('T', 'depth', 'gray')})
    Path(args.output).write_text(json.dumps(data, allow_nan=False))
    print(f"Reference RMS {data['rms']:.3f} px")
