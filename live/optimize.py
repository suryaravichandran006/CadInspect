"""Small-window bundle adjustment with CAD pose priors and verified revisit tracks."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def centre(camera):
    R, t = camera
    return -R.T @ t


def tracks(K, frames, cameras):
    sift = cv2.SIFT_create(nfeatures=650, contrastThreshold=.018)
    features = [sift.detectAndCompute(gray, mask) for gray, mask in frames]
    if any(desc is None or len(desc) < 2 for _, desc in features):
        return [], []
    matcher = cv2.BFMatcher()
    ref, desc = features[0]
    groups = [[(0, p.pt)] for p in ref]
    for j, (keys, other) in enumerate(features[1:], 1):
        used = set()
        pairs = matcher.knnMatch(desc, other, k=2)
        for a, b in sorted(pairs, key=lambda pair: pair[0].distance):
            if a.distance < .72*b.distance and a.trainIdx not in used:
                groups[a.queryIdx].append((j, keys[a.trainIdx].pt))
                used.add(a.trainIdx)
    projection = [K @ np.column_stack((R, t)) for R, t in cameras]
    distances = np.linalg.norm(np.array(list(map(centre, cameras)))-centre(cameras[0]), axis=1)
    accepted = []
    for group in groups:
        if len(group) < 3:
            continue
        j, uv = max(group, key=lambda obs: distances[obs[0]])
        if distances[j] < .025*cameras[0][1][2]:
            continue
        X = cv2.triangulatePoints(projection[0], projection[j], np.array(group[0][1]).reshape(2, 1),
                                  np.array(uv).reshape(2, 1)).ravel()
        if abs(X[3]) < 1e-9:
            continue
        X /= X[3]
        valid = []
        for i, point in group:
            q = projection[i] @ X
            if q[2] > 0 and np.linalg.norm(q[:2]/q[2]-point) < 2:
                valid.append((i, point))
        if len(valid) >= 3 and valid[0][0] == 0:
            accepted.append((X[:3], valid))
    accepted.sort(key=lambda item: -len(item[1]))
    accepted = accepted[:180]
    loops = []
    for j in range(3, len(cameras)):
        visits = [obs for _, g in accepted for i, obs in g if i == j]
        if (len(visits) >= 15 and distances[j] < .025*cameras[0][1][2]
                and max(distances[:j]) > .033*cameras[0][1][2]
                and min(np.ptp(visits, axis=0)) > 35):
            loops.append(j)
    return accepted, loops


def optimize(K, frames, cameras):
    landmarks, loops = tracks(K, frames, cameras)
    info = dict(tracks=len(landmarks), revisits=loops, adjusted=False)
    if len(landmarks) < 15:
        return cameras, info
    poses = np.array([np.r_[cv2.Rodrigues(R)[0].ravel(), t] for R, t in cameras])
    start = np.r_[poses[1:].ravel(), np.array([p for p, _ in landmarks]).ravel()]
    offset = poses[1:].size
    # The first camera fixes the global gauge. CAD priors retain metric scale.
    obs = [(i, j, uv) for j, (_, group) in enumerate(landmarks) for i, uv in group]
    ci, pi = np.array([(i, j) for i, j, _ in obs]).T
    xy = np.array([uv for _, _, uv in obs])
    sparsity = lil_matrix((len(obs)*2+offset, len(start)), dtype=int)
    for k, (i, j, _) in enumerate(obs):
        if i:
            sparsity[2*k:2*k+2, 6*(i-1):6*i] = 1
        sparsity[2*k:2*k+2, offset+3*j:offset+3*j+3] = 1
    for i in range(offset):
        sparsity[len(obs)*2+i, i] = 1

    def unpack(params):
        rv = np.vstack([poses[0], params[:offset].reshape(-1, 6)])
        return np.array([cv2.Rodrigues(v[:3])[0] for v in rv]), rv[:, 3:]

    def residual(params):
        R, t = unpack(params)
        xyz = params[offset:].reshape(-1, 3)[pi]
        q = (np.einsum('nij,nj->ni', R[ci], xyz)+t[ci]) @ K.T
        delta = q[:, :2]/np.maximum(.001, q[:, 2:])-xy
        prior = (params[:offset]-start[:offset]).reshape(-1, 6)/[.01, .01, .01, 1.5, 1.5, 1.5]
        return np.r_[delta.ravel(), prior.ravel()]

    def rms(x):
        return float(np.sqrt(np.mean(residual(x)[:-offset]**2)*2))
    solution = least_squares(residual, start, jac_sparsity=sparsity.tocsr(), x_scale='jac',
                             loss='soft_l1', f_scale=.8, max_nfev=25)
    before, after = rms(start), rms(solution.x)
    info.update(beforePx=before, candidatePx=after)
    delta = (solution.x[:offset]-start[:offset]).reshape(-1, 6)
    if after < before and abs(delta[:, :3]).max() < .035 and abs(delta[:, 3:]).max() < 5:
        info['adjusted'] = True
        return list(zip(*unpack(solution.x))), info
    return cameras, info
