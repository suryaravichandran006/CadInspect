"""Reproduce clean comparisons and deterministic, development-set stress tests."""
import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import cv2
import numpy as np

from dataset import Dataset
from inspect_parts import inspect, run, STATUS
from registration import structural
from render import bounded

OPERATIONS = ('brightness', 'contrast', 'gamma', 'noise', 'blur', 'rotation', 'translation', 'scale', 'occlusion')


def baseline_module():
    spec = importlib.util.spec_from_file_location('original_baseline', Path(__file__).with_name('baseline')/'inspect_parts.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    return original


def perturb(rgb, operation, rng, box=None):
    h, w = rgb.shape[:2]
    matrix = np.eye(2, 3)
    if operation == 'brightness':
        rgb = rgb.astype(np.float32) - 28
    elif operation == 'contrast':
        rgb = (rgb.astype(np.float32)-127.5)*.68+127.5
    elif operation == 'gamma':
        rgb = 255.*(rgb.astype(np.float32)/255.)**1.38
    elif operation == 'noise':
        rgb = rgb.astype(np.float32) + rng.normal(0, 6, (h, w, 1))
    elif operation == 'blur':
        rgb = cv2.GaussianBlur(rgb, (9, 9), 1.35)
    elif operation in ('rotation', 'translation', 'scale'):
        matrix = cv2.getRotationMatrix2D((w/2, h/2), 5 if operation == 'rotation' else 0,
                                         1.065 if operation == 'scale' else 1)
        if operation == 'translation':
            matrix[:, 2] += [31, -22]
        rgb = cv2.warpAffine(rgb, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    elif operation == 'occlusion' and box:
        x, y, bw, bh = box
        rgb = rgb.copy()
        cv2.rectangle(rgb, (x-bw//4, y-bh//4), (x+int(bw*.75), y+bh+bh//4),
                      (46, 112, 164), cv2.FILLED)
    return np.clip(rgb, 0, 255).astype(np.uint8), matrix


def status_map(rows):
    return {p['id']: 'REVIEW_REQUIRED' if p['status'] == 'REVIEW' else p['status'] for p in rows}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def pairwise_auc(negative, positive):
    return float(np.mean([float(a > b) + .5*float(a == b) for a in positive for b in negative]))


def sift_trial(cad, real, stencil, parts, accepted_matrix):
    """Compare a CAD-datum-only SIFT/RANSAC fit with the retained alignment."""
    device = cv2.SIFT_create(nfeatures=700)
    ids = [p['id'] for p in parts if structural(p)]
    cad_mask = np.isin(stencil, ids).astype(np.uint8)*255
    cad_keypoints, cad_desc = device.detectAndCompute(cv2.cvtColor(cad, cv2.COLOR_RGB2GRAY), cad_mask)
    real_keypoints, real_desc = device.detectAndCompute(cv2.cvtColor(real, cv2.COLOR_RGB2GRAY), None)
    result = {'cad_keypoints': len(cad_keypoints), 'real_keypoints': len(real_keypoints),
              'ratio_matches': 0, 'ransac_inliers': 0, 'fit_accepted': False, 'mean_disagreement_px': None}
    if cad_desc is None or real_desc is None or len(real_desc) < 2:
        return result
    neighbors = cv2.BFMatcher(cv2.NORM_L2).knnMatch(cad_desc, real_desc, k=2)
    selected = {}
    for first, second in neighbors:
        if first.distance < .75*second.distance and (
                first.trainIdx not in selected or first.distance < selected[first.trainIdx].distance):
            selected[first.trainIdx] = first
    result['ratio_matches'] = len(selected)
    if len(selected) < 4:
        return result
    src = np.float32([cad_keypoints[m.queryIdx].pt for m in selected.values()])
    dst = np.float32([real_keypoints[m.trainIdx].pt for m in selected.values()])
    cv2.setRNGSeed(1204)
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4)
    if matrix is None or inliers is None:
        return result
    mask = inliers.ravel().astype(bool)
    result['ransac_inliers'] = int(mask.sum())
    w, h = cad.shape[1::-1]
    span = np.ptp(src[mask], axis=0)
    degrees = abs(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    size = np.linalg.norm(matrix[:, 0])
    x, y, box_w, box_h = cv2.boundingRect(cad_mask)
    centers = np.array([[[x, y], [x+box_w, y], [x, y+box_h], [x+box_w, y+box_h]]], dtype=np.float32)
    shift = np.mean(cv2.transform(centers, matrix)-centers, axis=1)[0]
    result['fit_accepted'] = bool(mask.sum() >= 7 and mask.mean() >= .50 and min(span/[w, h]) >= .14
                                  and .88 <= size <= 1.12 and degrees <= 10 and max(abs(shift)) <= .075*w)
    result['mean_disagreement_px'] = round(float(np.linalg.norm(
        cv2.transform(centers, matrix)-cv2.transform(centers, np.asarray(accepted_matrix)), axis=2).mean()), 2)
    return result


def pretrained_trial(weights, observations, out, device_name):
    import hashlib
    import torch
    from torchvision.models import mobilenet_v3_small

    digest = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
    if not digest.startswith('047dcff4'):
        raise ValueError('Trial requires the published MobileNetV3-Small ImageNet checkpoint')
    torch.set_num_threads(2)
    device = torch.device(device_name)
    model = mobilenet_v3_small()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    encoder = model.features.to(device).eval()
    crops, metadata = [], []
    for report, cad, real in observations:
        for part in report['parts']:
            if part['status'] == 'NOT_VISIBLE' or not part['cad_bbox'] or not part['expected_bbox']:
                continue
            if not any(term in part['name'].lower() for term in ('washer', 'bolt', 'nut')):
                continue
            for image, box in ((cad, part['cad_bbox']), (real, part['expected_bbox'])):
                x0, y0, x1, y1 = bounded(box, image.shape[1], image.shape[0], round(max(box[2:])*.20))
                crop = image[y0:y1, x0:x1]
                side = max(crop.shape[:2])
                dy, dx = side-crop.shape[0], side-crop.shape[1]
                crop = cv2.copyMakeBorder(crop, dy//2, dy-dy//2, dx//2, dx-dx//2, cv2.BORDER_REPLICATE)
                crops.append(cv2.resize(crop, (160, 160), interpolation=cv2.INTER_LINEAR))
            metadata.append({'sample': report['sample'], 'id': part['id'], 'part': part['display_name'],
                             'engine_status': part['status'], 'pretrained_cosine': 0.})
    started = time.perf_counter()
    features = []
    with torch.inference_mode():
        for start in range(0, len(crops), 16):
            batch = torch.as_tensor(np.stack(crops[start:start+16]), device=device).permute(0, 3, 1, 2).float()/255
            mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
            std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
            vectors = encoder((batch-mean)/std).mean(dim=(2, 3))
            features.append(torch.nn.functional.normalize(vectors).cpu().numpy())
    features = np.concatenate(features)
    time_ms = (time.perf_counter()-started)*1000
    for item, score in zip(metadata, (features[0::2]*features[1::2]).sum(axis=1)):
        item['pretrained_cosine'] = round(float(score), 5)
    write_csv(out/'pretrained_trial.csv', metadata)
    # Explicitly descriptive. Engine predictions are only a comparison group.
    absent = [i['pretrained_cosine'] for i in metadata if i['engine_status'] == 'ABSENT']
    present = [i['pretrained_cosine'] for i in metadata if i['engine_status'] == 'PRESENT']
    return {'encoder': 'ImageNet MobileNetV3-Small', 'checkpoint_sha256': digest, 'device': device_name,
            'component_pairs': len(metadata), 'forward_ms': round(time_ms, 1),
            'median_present_cosine': round(statistics.median(present), 3),
            'median_absent_cosine': round(statistics.median(absent), 3),
            'descriptive_ranking_agreement_auc': round(pairwise_auc(absent, present), 3),
            'strongest_absent_cosine': round(max(absent), 3), 'weakest_present_cosine': round(min(present), 3),
            'retained': False, 'label_basis': 'Clean engine outputs; no independent accuracy inference'}


def evaluate(dataset, out, weights=None, device='cpu'):
    out.mkdir(exist_ok=True, parents=True)
    original = baseline_module()
    clean, changes, template, detailed, observations, sift = [], [], [], [], [], []
    for number, sample in enumerate(dataset.samples):
        cad, real, stencil, parts, _ = dataset.load(sample)
        original_parts = [{'StencilValue': p['id'], 'Name': p['name']} for p in parts]
        started = time.perf_counter()
        base, _, _ = original.inspect(cad, real, stencil, original_parts)
        base_ms = (time.perf_counter()-started)*1000
        report, _, _, _ = run(dataset, sample)
        sift.append(dict(sample=sample.key, **sift_trial(cad, real, stencil, parts, report['registration']['matrix'])))
        observations.append((report, cad, real))
        base_state, new_state = status_map(base), status_map(report['parts'])
        clean.append({'sample': sample.key, 'baseline_ms': round(base_ms, 1), 'engine_ms': report['engine_ms'],
                      'processing_ms': report['processing_ms'], 'baseline': dict(Counter(base_state.values())),
                      'improved': report['counts'], 'registration': report['registration']['method'],
                      'absent': [p['id'] for p in report['parts'] if p['status'] == 'ABSENT'],
                      'review': [p['id'] for p in report['parts'] if p['status'] == 'REVIEW_REQUIRED']})
        for p in report['parts']:
            template.append({'sample': sample.key, 'component_id': p['id'], 'component_name': p['name'],
                             'cad_bbox': p['cad_bbox'], 'label': '', 'observable': '', 'label_status': 'unverified',
                             'reviewer': '', 'notes': ''})
        photo_focus = [p for p in report['parts'] if p['status'] == 'PRESENT' and p['expected_bbox']
                       and 35 <= min(p['expected_bbox'][2:]) and max(p['expected_bbox'][2:]) <= 150]
        photo_center = np.array(real.shape[1::-1])/2
        target = min(photo_focus, key=lambda p: np.linalg.norm(np.array(p['expected_center'])-photo_center),
                     default=None)
        rng = np.random.default_rng(1204 + number)
        for operation in OPERATIONS:
            modified, transform = perturb(real, operation, rng, target['expected_bbox'] if target else None)
            old_rows, _, old_gate = original.inspect(cad, modified, stencil, original_parts)
            new_rows, registration, _ = inspect(cad, modified, stencil, parts)
            previous, current = status_map(old_rows), status_map(new_rows)
            ids = [i for i in new_state if base_state[i] != 'NOT_VISIBLE' and new_state[i] != 'NOT_VISIBLE'
                   and not (operation == 'occlusion' and target and i == target['id'])]
            row = {'sample': sample.key, 'operation': operation, 'common_visible': len(ids),
                   'baseline_unchanged': sum(previous[i] == base_state[i] for i in ids),
                   'improved_unchanged': sum(current[i] == new_state[i] for i in ids),
                   'baseline_alignment_gate': old_gate, 'improved_alignment_accepted': registration['reliable'],
                   'baseline_new_absent': sum(previous[i] == 'ABSENT' and base_state[i] != 'ABSENT' for i in ids),
                   'improved_new_absent': sum(current[i] == 'ABSENT' and new_state[i] != 'ABSENT' for i in ids),
                   'occluded_component': target['id'] if operation == 'occlusion' and target else None,
                   'baseline_occluded_status': previous[target['id']] if operation == 'occlusion' and target else None,
                   'improved_occluded_status': current[target['id']] if operation == 'occlusion' and target else None,
                   'pose_transfer_error_px': None}
            if registration['reliable'] and operation in ('rotation', 'translation', 'scale'):
                m = np.array(registration['matrix'])
                expected = transform @ np.vstack([report['registration']['matrix'], [0, 0, 1]])
                xy = np.array([p['expected_center'] for p in report['parts'] if p['id'] in ids])
                points = cv2.transform(xy[None], cv2.invertAffineTransform(np.array(report['registration']['matrix'])))[0]
                actual_xy = cv2.transform(points[None], m)[0]
                expected_xy = cv2.transform(points[None], expected)[0]
                row['pose_transfer_error_px'] = round(float(np.mean(np.linalg.norm(actual_xy-expected_xy, axis=1))), 2)
            changes.append(row)
            detailed.extend({'sample': sample.key, 'operation': operation, 'id': i,
                             'baseline_clean': base_state[i], 'baseline_perturbed': previous[i],
                             'improved_clean': new_state[i], 'improved_perturbed': current[i],
                             'in_consistency_denominator': i in ids} for i in new_state)
    write_csv(out/'clean_comparison.csv', [
        dict(sample=r['sample'], baseline_ms=r['baseline_ms'], engine_ms=r['engine_ms'],
             processing_ms=r['processing_ms'], registration=r['registration'], absent=r['absent'],
             review=r['review'], **{f'{mode}_{s.lower()}': r[mode].get(s, 0)
                                   for mode in ('baseline', 'improved') for s in STATUS})
        for r in clean])
    write_csv(out/'perturbations.csv', changes)
    write_csv(out/'perturbation_components.csv', detailed)
    write_csv(out/'manual_annotation_template.csv', template)
    write_csv(out/'sift_registration_trial.csv', sift)
    summary = {'python': sys.version.split()[0], 'platform': platform.platform(), 'opencv': cv2.__version__,
               'clean': clean, 'median_processing_ms': round(statistics.median(r['processing_ms'] for r in clean), 1),
               'median_engine_ms': round(statistics.median(r['engine_ms'] for r in clean), 1),
               'median_baseline_engine_ms': round(statistics.median(r['baseline_ms'] for r in clean), 1),
               'clean_visible': sum(sum(r['improved'][s] for s in STATUS[:3]) for r in clean),
               'clean_review': sum(r['improved']['REVIEW_REQUIRED'] for r in clean),
               'robustness': {}, 'independent_ground_truth': False,
               'sift_ransac': {'accepted': sum(r['fit_accepted'] for r in sift), 'samples': len(sift)}}
    for operation in OPERATIONS:
        rows = [r for r in changes if r['operation'] == operation]
        keys = ('common_visible', 'baseline_unchanged', 'improved_unchanged', 'baseline_new_absent', 'improved_new_absent')
        summary['robustness'][operation] = {k: sum(r[k] for r in rows) for k in keys}
    if weights:
        summary['pretrained'] = pretrained_trial(weights, observations, out, device)
    (out/'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('--out', type=Path, default=Path('evaluation'))
    parser.add_argument('--mobilenet-weights')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'mps'))
    args = parser.parse_args()
    evaluate(Dataset(args.dataset), args.out, args.mobilenet_weights, args.device)
