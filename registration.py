"""Bounded CAD-to-photo similarity registration using structural edge alignment."""
import cv2
import numpy as np

REG_WIDTH = 400
IDENTITY = np.eye(2, 3, dtype=np.float32)


def structural(part):
    return any(word in part['name'].lower() for word in ('box', 'cover', 'plate', 'frame', 'housing', 'base', 'body', 'chassis'))


def edge_field(gray, thresholds=(22, 57)):
    smoothed = cv2.GaussianBlur(gray, (5, 5), .85)
    dx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1)
    edges = cv2.Canny(smoothed, *thresholds)
    directions = np.floor((np.arctan2(dy, dx) % np.pi) / (np.pi / 4) + .5).astype(np.uint8) % 4
    return edges, directions


def datum_points(stencil, parts):
    stable_ids = [p['id'] for p in parts if structural(p)]
    support = np.isin(stencil, stable_ids).astype(np.uint8)
    size = stencil.size
    regions = [support] + [(stencil == i).astype(np.uint8) for i in stable_ids]
    points = []
    for region in regions:
        if region.sum() < .015 * size:
            continue
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour) < 75:
                continue
            xy = contour[:, 0]
            tangent = np.roll(xy, -3, axis=0) - np.roll(xy, 3, axis=0)
            chosen = np.linalg.norm(tangent, axis=1) >= 4
            sample = np.flatnonzero(chosen)[::2]
            angles = (np.arctan2(tangent[sample, 0], -tangent[sample, 1]) % np.pi)
            if len(sample):
                points.append(np.column_stack((xy[sample], angles)))
    if not points:
        return np.empty((0, 3))
    joined = np.concatenate(points)
    return joined[np.sort(np.unique(joined[:, :2], axis=0, return_index=True)[1])]


def affinities(gray):
    edges, directions = edge_field(gray, (19, 48))
    fields, distances = [], []
    for orientation in range(4):
        compatible = ((directions - orientation) % 4 != 2) & (edges > 0)
        distance = cv2.distanceTransform((~compatible).astype(np.uint8), cv2.DIST_L2, 5)
        distances.append(distance)
        fields.append(np.exp(-np.minimum(distance, 20) ** 2 / (2 * 1.65 ** 2)).astype(np.float32))
    return np.stack(fields), np.stack(distances)


def transformed(points, matrix):
    xy = np.rint(points[:, :2] @ matrix[:, :2].T + matrix[:, 2]).astype(np.int32)
    angle = np.arctan2(matrix[1, 0], matrix[0, 0])
    direction = np.floor(((points[:, 2] + angle) % np.pi) / (np.pi / 4) + .5).astype(int) % 4
    return xy, direction


def values(points, matrix, maps, outside=0.0):
    xy, bins = transformed(points, matrix)
    x, y = xy.T
    valid = (x >= 0) & (x < maps.shape[2]) & (y >= 0) & (y < maps.shape[1])
    scores = np.full(len(points), outside, dtype=np.float32)
    scores[valid] = maps[bins[valid], y[valid], x[valid]]
    return scores


def refine(seed, center, fit, maps, margin):
    best = seed
    for angle_step, scale_step, shift_step in ((2, .025, 2), (1, .0125, 1), (.5, .00625, .5)):
        score, degrees, scale, matrix = best
        base = cv2.getRotationMatrix2D(center, degrees, scale)
        delta = matrix[:, 2] - base[:, 2]
        for da in (-angle_step, 0, angle_step):
            for ds in (-scale_step, 0, scale_step):
                trial = cv2.getRotationMatrix2D(center, degrees+da, scale+ds)
                if abs(degrees+da) > 10 or not .88 <= scale+ds <= 1.12:
                    continue
                for dx in (-shift_step, 0, shift_step):
                    for dy in (-shift_step, 0, shift_step):
                        if np.max(np.abs(delta + (dx, dy))) > margin:
                            continue
                        candidate = trial.copy()
                        candidate[:, 2] += delta + (dx, dy)
                        score = float(values(fit, candidate, maps).mean())
                        if score > best[0]:
                            best = (score, degrees+da, scale+ds, candidate)
    return best


def register(real, stencil, parts):
    ratio = min(REG_WIDTH / real.shape[1], 1)
    size = (round(real.shape[1] * ratio), round(real.shape[0] * ratio))
    small_mask = cv2.resize(stencil, size, interpolation=cv2.INTER_NEAREST)
    points = datum_points(small_mask, parts)
    diagnostic = {'method': 'rejected', 'reliable': False, 'datum_points': len(points),
                  'matrix': IDENTITY.tolist()}
    if len(points) < 100:
        return IDENTITY.copy(), dict(diagnostic, reason='Insufficient distributed structural datums')
    real_small = cv2.resize(real, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(real_small, cv2.COLOR_RGB2GRAY)
    maps, distances = affinities(gray)
    center = tuple(np.mean(points[:, :2], axis=0))
    fit_mask = np.arange(len(points)) % 4 != 0
    fit, verify = points[fit_mask], points[~fit_mask]
    identity_score = float(values(verify, IDENTITY, maps).mean())
    diameter = np.ptp(points[:, :2], axis=0)
    spread = min(diameter / np.array(size))
    diagnostic.update(identity_score=round(identity_score, 3), datum_spread=round(float(spread), 3))
    if float(maps.max()) < .01 or spread < .16:
        return IDENTITY.copy(), dict(diagnostic, reason='Weak or poorly distributed structural signal')

    # Correlate sparse oriented datum templates over a bounded translation window.
    margin = max(10, round(size[0] * .072))
    seeds = [(float(values(fit, IDENTITY, maps).mean()), 0., 1., IDENTITY.copy())]
    for degrees in range(-8, 9, 2):
        for scale in (.90, .925, .95, .975, 1., 1.025, 1.05, 1.075, 1.10):
            matrix = cv2.getRotationMatrix2D(center, degrees, scale)
            xy, directions = transformed(fit, matrix)
            x, y = xy.T
            bx, by = int(x.min()), int(y.min())
            bw, bh = int(x.max()) - bx + 1, int(y.max()) - by + 1
            x0, y0 = max(0, bx-margin), max(0, by-margin)
            x1, y1 = min(size[0], bx+bw+margin), min(size[1], by+bh+margin)
            if x1-x0 < bw or y1-y0 < bh:
                continue
            correlation = np.zeros((y1-y0-bh+1, x1-x0-bw+1), np.float32)
            for orientation in range(4):
                selected = directions == orientation
                if not selected.any():
                    continue
                template = np.zeros((bh, bw), np.float32)
                np.add.at(template, (y[selected]-by, x[selected]-bx), 1)
                correlation += cv2.matchTemplate(maps[orientation, y0:y1, x0:x1], template, cv2.TM_CCORR)
            _, score, _, (lx, ly) = cv2.minMaxLoc(correlation)
            score = score / len(fit) - .009 * abs(degrees) / 8 - .012 * abs(1 - scale) / .1
            matrix[:, 2] += (lx+x0-bx, ly+y0-by)
            seeds.append((score, degrees, scale, matrix))
    finalists = [refine(seed, center, fit, maps, margin)
                 for seed in sorted(seeds, key=lambda item: -item[0])[:3]]
    _, degrees, scale, matrix = max(finalists, key=lambda item: item[0])
    refined_score = float(values(verify, matrix, maps).mean())
    moved = verify[:, :2] @ matrix[:, :2].T + matrix[:, 2] - verify[:, :2]
    align_equivalent = np.percentile(np.linalg.norm(moved, axis=1), 95) < max(1.25, 2.5*ratio)
    if identity_score >= .48 and (refined_score < identity_score + .026 or align_equivalent):
        matrix, degrees, scale = IDENTITY.copy(), 0., 1.
    heldout = values(verify, matrix, maps)
    x, y = verify[:, :2].T
    group_scores = [float(heldout[zone].mean()) for zone in
                    (x < center[0], x >= center[0], y < center[1], y >= center[1]) if zone.sum() >= 15]
    residual = values(verify, matrix, distances, outside=25)
    displacement = np.mean(verify[:, :2] @ matrix[:, :2].T + matrix[:, 2] - verify[:, :2], axis=0) / ratio
    reliable = float(heldout.mean()) >= .46 and len(group_scores) == 4 and min(group_scores) >= .25
    matrix[:, 2] /= ratio
    diagnostic.update(method=('identity' if np.allclose(matrix, IDENTITY) else 'structural similarity') if reliable else 'rejected',
                      reliable=bool(reliable), matrix=matrix.round(5).tolist(), rotation_deg=round(float(degrees), 2),
                      scale=round(float(scale), 4), mean_shift_px=displacement.round(2).tolist(),
                      heldout_score=round(float(heldout.mean()), 3),
                      weakest_datum_group=round(min(group_scores, default=0), 3),
                      median_edge_residual_px=round(float(np.median(residual) / ratio), 2),
                      reason='Distributed structural edges support this view' if reliable else 'Spatial datum agreement below threshold')
    return matrix if reliable else IDENTITY.copy(), diagnostic
