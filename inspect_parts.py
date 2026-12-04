"""Run training-free CAD-guided inspection on a supplied archive or directory."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import time

import cv2
import numpy as np

from dataset import Dataset, short_name
from registration import register, structural

STATUS = ('PRESENT', 'ABSENT', 'REVIEW_REQUIRED', 'NOT_VISIBLE')
COLORS = dict(zip(STATUS, ((57, 194, 129), (249, 89, 93), (248, 188, 71), (146, 155, 168))))
KERNEL = np.ones((3, 3), np.uint8)
cv2.setNumThreads(2)


def geometry(stencil, component_id):
    binary = (stencil == component_id).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(binary)
    if not w or not h:
        return None, None, 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary[y:y+h, x:x+w], connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    cutoff = max(5, round(areas.max() * .025))
    keep = np.r_[False, areas >= cutoff]
    if not keep.any():
        return None, None, int(areas.sum())
    output = np.zeros_like(binary)
    output[y:y+h, x:x+w] = keep[labels]
    return output, list(cv2.boundingRect(output)), int(areas.sum())


def image_field(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Robust scene normalization retains local contrast scales under exposure changes.
    lo, hi = np.percentile(gray[::4, ::4], [5, 95])
    if hi-lo >= 18:
        norm = np.clip((gray.astype(np.float32)-lo)*170/(hi-lo)+35, 0, 255).astype(np.uint8)
    else:
        norm = gray
    filtered = cv2.GaussianBlur(norm, (3, 3), .62)
    gx = cv2.Sobel(filtered, cv2.CV_32F, 1, 0) / 8
    gy = cv2.Sobel(filtered, cv2.CV_32F, 0, 1) / 8
    edges = cv2.Canny(cv2.GaussianBlur(norm, (5, 5), .85), 23, 57)
    distance = cv2.distanceTransform(255-edges, cv2.DIST_L2, 5)
    return {'gray': filtered.astype(np.float32), 'raw': gray, 'gradient': np.hypot(gx, gy),
            'gx': gx, 'gy': gy, 'distance': distance}


def measure(region, box, field):
    x, y, w, h = box
    radius = max(4., np.sqrt(np.count_nonzero(region[y:y+h, x:x+w]) / np.pi))
    pad = int(max(13, radius * .9 + 3))
    y0, x0 = max(0, y-pad), max(0, x-pad)
    roi = np.s_[y0:y+h+pad, x0:x+w+pad]
    shape = region[roi]
    inside = shape > 0
    border = inside & (cv2.erode(shape, KERNEL) == 0)
    gray, gradient, distance = (field[name][roi] for name in ('gray', 'gradient', 'distance'))
    exterior = cv2.distanceTransform(1-shape, cv2.DIST_L2, 5)
    ring = (exterior > radius*.43) & (exterior < radius*.87)
    adjacent = gray[ring]
    return {'edge_support': float(np.mean(distance[border] <= max(3, min(9, .18*radius)))),
            'chamfer_px': float(np.mean(np.minimum(distance[border], 30))),
            'gradient_p90': float(np.percentile(gradient[inside], 90)),
            'texture_std': float(gray[inside].std()),
            'contrast': float(gray[inside].mean()-adjacent.mean()) if adjacent.size else 0.,
            'ring_texture': float(adjacent.std()) if adjacent.size else 0.}


def edge_candidates(region, box, field):
    """Find photo-supported offsets. Candidate boxes retain nominal extent."""
    x, y, w, h = box
    pad = round(max(4, min(19, .27 * min(w, h))))
    interface = region[y:y+h, x:x+w]
    contours, _ = cv2.findContours(interface, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points, tangents = [], []
    for contour in contours:
        xy = contour[:, 0]
        if len(xy) < 18:
            continue
        tangent = np.roll(xy, -3, axis=0) - np.roll(xy, 3, axis=0)
        sample = np.arange(0, len(xy), max(1, len(xy)//100))
        points.extend(xy[sample])
        tangents.extend(tangent[sample])
    if not points:
        return []
    points, tangents = np.array(points), np.array(tangents, dtype=float)
    normal = tangents[:, ::-1] * [-1, 1]
    normal /= np.maximum(1, np.linalg.norm(normal, axis=1))[:, None]
    offsets = [(dx, dy) for dx in range(-pad, pad+1, 2) for dy in range(-pad, pad+1, 2)
               if np.hypot(dx, dy) <= pad and x+dx >= 0 and y+dy >= 0
               and x+w+dx <= region.shape[1] and y+h+dy <= region.shape[0]]
    offsets = np.array([(0, 0)] + offsets)
    xx = x + offsets[:, 0, None] + points[:, 0]
    yy = y + offsets[:, 1, None] + points[:, 1]
    distances = field['distance'][yy, xx]
    local_radius = max(2.5, min(5., .08*min(w, h)))
    radial_support = np.exp(-distances**2/(2*local_radius**2))
    gx, gy, strength = (field[name][yy, xx] for name in ('gx', 'gy', 'gradient'))
    orientation = np.abs(gx*normal[:, 0] + gy*normal[:, 1]) / np.maximum(strength, .1)
    directional_support = (orientation*radial_support).sum(axis=1)/np.maximum(.01, radial_support.sum(axis=1))
    coverage = radial_support.mean(axis=1)
    ranking = coverage*.8 + directional_support*.20 - .09*np.linalg.norm(offsets, axis=1)/pad
    result = []
    for j in np.argsort(-ranking, kind='stable'):
        dx, dy = map(int, offsets[j])
        if any(np.hypot(dx-q['offset_px'][0], dy-q['offset_px'][1]) < max(4, pad/2)
               for q in result):
            continue
        if coverage[j] < .39 or ranking[j] < .42:
            continue
        result.append({'offset_px': [dx, dy], 'center': [round(x+dx+w/2, 1), round(y+dy+h/2, 1)],
                       'bbox': [x+dx, y+dy, w, h], 'contour_score': float(coverage[j]),
                       'orientation_score': float(directional_support[j]), 'rank': float(ranking[j])})
        if len(result) == 4:
            break
    for candidate in result:
        dx, dy = candidate['offset_px']
        candidate['edge_extent'] = extent_from_edges(points + [x+dx, y+dy], normal, box, field)
    return result


def extent_from_edges(points, normals, box, field):
    """Fit a robust envelope to photo edges close to the translated template."""
    _, _, w, h = box
    radius = max(3, min(8, round(.11 * min(w, h))))
    probes = points[:, None, :] + np.rint(normals[:, None, :] *
                                          np.arange(-radius, radius+1)[None, :, None]).astype(int)
    x = np.clip(probes[:, :, 0], 0, field['distance'].shape[1]-1)
    y = np.clip(probes[:, :, 1], 0, field['distance'].shape[0]-1)
    gx, gy = field['gx'][y, x], field['gy'][y, x]
    orient = np.abs(gx*normals[:, 0, None] + gy*normals[:, 1, None]) / np.maximum(.1, np.hypot(gx, gy))
    distance = field['distance'][y, x] + .10 * abs(np.arange(-radius, radius+1)) + .55*(1-orient)
    pick = distance.argmin(axis=1)
    index = np.arange(len(points))
    supported = (orient[index, pick] > .57) & (field['distance'][y[index, pick], x[index, pick]] < 1.1)
    if supported.sum() < max(14, .50*len(points)):
        return None
    matched = probes[index[supported], pick[supported]]
    x0, y0 = np.floor(np.percentile(matched, 2, axis=0)).astype(int)
    x1, y1 = np.ceil(np.percentile(matched, 98, axis=0)).astype(int)
    if not (.67*w <= x1-x0 <= 1.30*w and .67*h <= y1-y0 <= 1.30*h):
        return None
    return [int(x0), int(y0), int(x1-x0), int(y1-y0)]


def family(name):
    token = name.lower()
    return next((part for part in ('washer', 'nut', 'bolt', 'screw', 'pin') if part in token), token)


def conflicts(a, b):
    if a['family'] != b['family']:
        return False
    x, y, w, h = a['bbox']
    u, v, p, q = b['bbox']
    overlap = max(0, min(x+w, u+p)-max(x, u))*max(0, min(y+h, v+q)-max(y, v))
    separation = np.linalg.norm(np.array(a['center'])-b['center'])
    return overlap > .50 * min(w*h, p*q) and separation < .36 * min(w, h, p, q)


def assign(proposals):
    """Rank candidates globally with one-to-one, same-family spatial suppression."""
    ordered = sorted(((candidate['rank'], component, candidate)
                      for component, candidates in proposals.items() for candidate in candidates),
                     key=lambda entry: (-entry[0], entry[1]))
    assigned = {}
    for _, component, candidate in ordered:
        if component not in assigned and not any(conflicts(candidate, other) for other in assigned.values()):
            assigned[component] = candidate
    return assigned


def occlusion(real, region, box, visible_area):
    x, y, w, h = box
    if min(w, h) < 20:
        return 0.
    pad = max(8, min(w, h)//3)
    ys = slice(max(0, y-pad), y+h+pad)
    xs = slice(max(0, x-pad), x+w+pad)
    cm = region[ys, xs].astype(bool)
    lab = cv2.cvtColor(real[ys, xs], cv2.COLOR_RGB2LAB).astype(np.float32)
    yy, xx = np.indices(cm.shape)
    cx, cy = x-xs.start+w//2, y-ys.start+h//2
    seed = lab[max(0, cy-2):cy+3, max(0, cx-2):cx+3].reshape(-1, 3)
    color = np.median(seed, axis=0)
    distant = np.linalg.norm((lab-color)*[.40, 1.0, 1.0], axis=2) < 5
    # Require a connected patch extending well beyond a site's expected silhouette.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(distant.astype(np.uint8))
    k = labels[cy, cx]
    if not k or stats[k, cv2.CC_STAT_AREA] < 1.65*visible_area:
        return 0.
    patch = labels == k
    if patch[0, :].all() and patch[-1, :].all():
        return 0.
    span = (xx < cx-w*.55) | (xx > cx+w*.55) | (yy < cy-h*.55) | (yy > cy+h*.55)
    surround = ~cv2.dilate(cm.astype(np.uint8), KERNEL).astype(bool)
    contrast = np.linalg.norm(np.median(lab[surround & ~patch], axis=0)[1:]-color[1:]) if (surround & ~patch).any() else 0
    return float(np.mean(patch[cm])) if contrast > 12 and (patch & span).sum() > .35*visible_area else 0.


def classify(part, evidence, candidate, reliable, occluded, change, narrow_uncertain=False):
    if not reliable:
        return 'REVIEW_REQUIRED', 'Datum alignment could not be verified'
    if occluded >= .70:
        return 'NOT_VISIBLE', 'A continuous foreground patch obscures this mount'
    if occluded >= .34:
        return 'REVIEW_REQUIRED', 'A possible occluder crosses the expected mount'
    e = evidence
    if structural(part):
        if e['edge_support'] >= .51 and candidate:
            return 'PRESENT', 'Photographic edges support the structural silhouette'
        return 'REVIEW_REQUIRED', 'Structural contour has insufficient local support'
    if narrow_uncertain and not candidate:
        return 'REVIEW_REQUIRED', 'Registration residual is large relative to this thin visible feature'
    if e['gradient_p90'] < 4.5 and e['texture_std'] < 5 and e['edge_support'] < .23:
        return 'ABSENT', 'Mount shows a flat surface with no component contour'
    kind = family(part['name'])
    if kind in ('bolt', 'nut', 'screw') and e['gradient_p90'] < 11 and e['contrast'] < .5 and e['texture_std'] < 16.5:
        return 'ABSENT', 'Dark or recessed mount lacks fastener-head texture'
    if change is not None and change > .12:
        return 'REVIEW_REQUIRED', 'Local appearance differs from the explicitly selected reference'
    if kind in ('bolt', 'nut', 'screw') and e['texture_std'] < 18.5 and e['contrast'] < 12:
        return 'REVIEW_REQUIRED', 'Head texture and relief are atypical for an installed fastener'
    if candidate and e['gradient_p90'] >= 6.5:
        return 'PRESENT', 'Local photo edges and contrast support a component'
    return 'REVIEW_REQUIRED', 'Local contour or appearance evidence is inconclusive'


def center(box):
    x, y, w, h = box
    return [round(x+w/2, 1), round(y+h/2, 1)]


def inspect(cad, real, stencil, parts, reference=None, registration_result=None):
    matrix, registration = registration_result or register(real, stencil, parts)
    projected = cv2.warpAffine(stencil, matrix, real.shape[1::-1], flags=cv2.INTER_NEAREST)
    field = image_field(real)
    diff = None if reference is None else np.max(np.abs(real.astype(np.int16)-reference.astype(np.int16)), axis=2)
    proposals, rows, visuals = {}, [], {}
    minimum_area = max(28, round(175*(real.shape[1]/1600)**2))
    minimum_side = max(5, round(9*real.shape[1]/1600))
    for part in parts:
        component = part['id']
        nominal, nominal_box, total = geometry(stencil, component)
        region, expected_box, _ = geometry(projected, component)
        count = int(np.count_nonzero(region)) if region is not None else 0
        expected_area = int(np.count_nonzero(nominal)) if nominal is not None else 0
        visibility = min(1., count / max(1., expected_area * np.linalg.det(matrix[:, :2])))
        compactness = count/(expected_box[2]*expected_box[3]) if expected_box else 0.
        row = {'id': component, 'name': part['name'], 'display_name': short_name(part['name']),
               'cad_bbox': nominal_box, 'expected_bbox': expected_box,
               'expected_center': center(expected_box) if expected_box else None,
               'observed_bbox': None, 'observed_center': None, 'observed_extent_basis': None,
               'coherent_pixels': count, 'nominal_mask_pixels': total,
               'source_mask_pixels': part.get('source_pixels', total),
               'projected_visibility': round(visibility, 3), 'mask_compactness': round(compactness, 4),
               'possible_occlusion': 0.,
               'evidence': {}, 'reference_change': None, 'registration_reliable': registration['reliable']}
        if (not expected_box or not nominal_box or min(nominal_box[2:]) < minimum_side or expected_area < minimum_area
                or count < minimum_area
                or min(expected_box[2:]) < minimum_side or visibility < .50
                or (not structural(part) and compactness < .11)):
            row.update(status='NOT_VISIBLE', reason='No inspectable CAD mask or too little projected area in this view')
        else:
            e = measure(region, expected_box, field)
            row['evidence'] = e
            if registration['reliable'] and not structural(part):
                row['possible_occlusion'] = round(occlusion(real, region, expected_box, count), 3)
            if registration['reliable']:
                options = edge_candidates(region, expected_box, field)
                proposals[component] = [dict(option, family=family(part['name'])) for option in options]
            if diff is not None:
                row['reference_change'] = float(np.mean(diff[region > 0] > 18))
        if nominal is not None and region is not None and 'status' not in row:
            visuals[component] = (nominal, region)
        rows.append(row)
    registered = registration['reliable']
    assigned = assign(proposals)
    for row, part in zip(rows, parts):
        if 'status' in row:
            continue
        candidate = assigned.get(row['id'])
        e = row['evidence']
        if candidate:
            e.update({key: candidate[key] for key in ('contour_score', 'orientation_score', 'offset_px')})
        narrow_uncertain = min(row['expected_bbox'][2:]) <= 4*registration.get('median_edge_residual_px', 0)
        status, reason = classify(part, e, candidate, registered, row['possible_occlusion'],
                                  row['reference_change'], narrow_uncertain)
        row.update(status=status, reason=reason)
        if candidate and status == 'PRESENT':
            extent = candidate['edge_extent']
            row.update(observed_center=center(extent) if extent else candidate['center'], observed_bbox=extent,
                       observed_extent_basis='Envelope fitted to local photo edges' if extent
                       else 'Photo-supported center; extent did not pass edge-fit checks')
        row['evidence'] = {key: round(value, 4) if isinstance(value, float) else value for key, value in e.items()}
        if row['reference_change'] is not None:
            row['reference_change'] = round(row['reference_change'], 4)
    return rows, registration, visuals


def run(dataset, sample, reference=False):
    start = time.perf_counter()
    cad, real, stencil, parts, mapping = dataset.load(sample)
    ref = None
    detection = time.perf_counter()
    registration_result = register(real, stencil, parts)
    if reference and sample.reference and sample.real != sample.reference:
        candidate = dataset.image(sample.reference)
        if abs((candidate.shape[1]/candidate.shape[0])/(real.shape[1]/real.shape[0])-1) <= .02:
            candidate = cv2.resize(candidate, real.shape[1::-1], interpolation=cv2.INTER_AREA)
            ref_matrix, ref_diagnostics = register(candidate, stencil, parts)
            matrix, diagnostics = registration_result
            if diagnostics['reliable'] and ref_diagnostics['reliable']:
                relative = np.vstack([matrix, [0, 0, 1]]) @ np.linalg.inv(np.vstack([ref_matrix, [0, 0, 1]]))
                ref = cv2.warpAffine(candidate, relative[:2], real.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
    rows, registration, visuals = inspect(cad, real, stencil, parts, ref, registration_result)
    counts = Counter(row['status'] for row in rows)
    end = time.perf_counter()
    report = {'sample': sample.key, 'case': sample.case, 'image': sample.real,
              'mode': 'reference-assisted' if ref is not None else 'CAD-only',
              'reference_requested': reference, 'reference_image': sample.reference if ref is not None else None,
              'counts': {s: counts[s] for s in STATUS}, 'total': len(rows),
              'registration': registration, 'mask_validation': mapping,
              'coordinate_frame': {'width': real.shape[1], 'height': real.shape[0],
                                   'origin': 'top left', 'units': 'resized image pixels',
                                   'bbox_format': 'x,y,width,height'},
              'processing_ms': round((end-start)*1000, 1), 'engine_ms': round((end-detection)*1000, 1),
              'parts': rows}
    return report, cad, real, visuals


def csv_text(report):
    rows = report['parts']
    with io.StringIO(newline='') as stream:
        fields = list(rows[0]) + ['sample', 'mode', 'registration_method']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flattened = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()}
            writer.writerow(dict(flattened, sample=report['sample'], mode=report['mode'],
                                 registration_method=report['registration']['method']))
        return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', help='Original ZIP or extracted dataset directory')
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--reference', action='store_true', help='Opt in to known-view reference screening')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(args.dataset)
    from render import write_report
    for sample in dataset.samples:
        report, cad, real, visuals = run(dataset, sample, args.reference)
        write_report(args.out, report, cad, real, visuals)
        print(sample.key, report['counts'], report['registration']['method'], report['processing_ms'], 'ms', flush=True)


if __name__ == '__main__':
    main()
