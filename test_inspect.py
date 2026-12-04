"""Regression tests for the CAD-only engine and its local dashboard endpoints."""
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from dashboard import dashboard_handler
from dataset import Dataset, decode, parse_mapping
from inspect_parts import assign, classify, geometry, inspect, run
from registration import register
from render import write_report


def synthetic():
    mask = np.zeros((270, 360), np.uint16)
    cv2.rectangle(mask, (65, 39), (291, 228), 1, cv2.FILLED)
    cv2.rectangle(mask, (103, 72), (252, 194), 2, cv2.FILLED)
    cv2.circle(mask, (172, 126), 15, 3, cv2.FILLED)
    cad = np.zeros((*mask.shape, 3), np.uint8) + 30
    cad[mask == 1] = [130, 145, 141]
    cad[mask == 2] = [87, 92, 105]
    cad[mask == 3] = [211, 210, 210]
    parts = [{'id': 1, 'name': 'Box'}, {'id': 2, 'name': 'Plate'},
             {'id': 3, 'name': 'Bolt'}, {'id': 4, 'name': 'Hidden washer'}]
    return cad, mask, parts


class StencilTests(unittest.TestCase):
    def test_unknown_flat_patch_is_rejected(self):
        parts = parse_mapping({'Bolt': 7}, 'mask.png')
        rgb = np.zeros((24, 24, 3), np.uint8)
        rgb[3:20, 3:20, 0] = 11
        with self.assertRaises(ValueError):
            decode(rgb, parts)

    def test_rgb_transition_is_ignored(self):
        parts = parse_mapping({'M8': [240, 0, 0], 'M10': [0, 120, 0]}, 'mask.png')
        rgb = np.zeros((12, 12, 3), np.uint8)
        rgb[3:9, 3:6] = [240, 0, 0]
        rgb[3:9, 6] = [120, 60, 0]
        rgb[3:9, 7:9] = [0, 120, 0]
        mask, details = decode(rgb, parts)
        self.assertEqual(details['ignored_boundary_pixels'], 6)
        self.assertEqual(set(np.unique(mask)), {0, 1, 2})

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            parse_mapping({'Bolt': 7, 'Washer': 7}, 'mask.png')

    def test_disjoint_geometry_and_noise(self):
        mask = np.zeros((36, 36), np.uint16)
        mask[3:11, 3:11] = mask[20:27, 21:29] = mask[30, 30] = 7
        region, box, count = geometry(mask, 7)
        self.assertEqual(count, 121)
        self.assertEqual(region.sum(), 120)
        self.assertEqual(box, [3, 3, 26, 24])

    def test_generic_asset_discovery_and_loading(self):
        cad, mask, _ = synthetic()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.fromarray(cad).save(root/'assembly_CAD.png')
            Image.fromarray(cad).save(root/'assembly_Real.jpeg')
            Image.fromarray(mask.astype(np.uint8)).save(root/'assembly_Mask.png')
            (root/'assembly_PartNamesToPixelMap.json').write_text(json.dumps({'Box': 1, 'Plate': 2, 'Bolt': 3}))
            dataset = Dataset(root)
            self.assertEqual(len(dataset.samples), 1)
            _, _, decoded, _, _ = dataset.load(dataset.samples[0])
            np.testing.assert_array_equal(mask, decoded)

    def test_incomplete_asset_set_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary)/'assembly_Real.jpeg').touch()
            with self.assertRaisesRegex(ValueError, 'Missing CAD'):
                Dataset(temporary)


class EngineTests(unittest.TestCase):
    def test_identity_view(self):
        cad, mask, parts = synthetic()
        matrix, diagnostics = register(cad, mask, parts)
        self.assertTrue(diagnostics['reliable'])
        np.testing.assert_allclose(matrix, np.eye(2, 3), atol=.8)

    def test_geometric_registration(self):
        cad, mask, parts = synthetic()
        truth = cv2.getRotationMatrix2D((180, 135), 5, 1.04)
        truth[:, 2] += (11, -9)
        real = cv2.warpAffine(cad, truth, cad.shape[1::-1], borderValue=(30, 30, 30))
        matrix, diagnostics = register(real, mask, parts)
        coordinates = np.array([[[115., 80.], [201., 145.], [239., 202.]]])
        self.assertTrue(diagnostics['reliable'])
        self.assertLess(np.max(np.linalg.norm(cv2.transform(coordinates, matrix) -
                                              cv2.transform(coordinates, truth), axis=-1)), 4.)

    def test_blank_view_abstains(self):
        cad, mask, parts = synthetic()
        rows, diagnostics, _ = inspect(cad, np.zeros_like(cad), mask, parts)
        self.assertFalse(diagnostics['reliable'])
        self.assertEqual({r['status'] for r in rows}, {'REVIEW_REQUIRED', 'NOT_VISIBLE'})

    def test_absence_visible_and_occlusion_overrides(self):
        part = {'name': 'Bolt'}
        features = {'gradient_p90': 0., 'texture_std': .2, 'edge_support': .02, 'contrast': -2}
        self.assertEqual(classify(part, features, None, True, 0, None)[0], 'ABSENT')
        self.assertEqual(classify(part, features, None, True, .8, None)[0], 'NOT_VISIBLE')
        self.assertEqual(classify(part, features, None, True, .5, None)[0], 'REVIEW_REQUIRED')

    def test_localization_and_visibility_separate_expected_observed(self):
        cad, mask, parts = synthetic()
        real = cad.copy()
        real[mask == 3] = [87, 92, 105]
        cv2.circle(real, (177, 126), 15, (211, 210, 210), cv2.FILLED)
        rows, diagnostics, _ = inspect(cad, real, mask, parts)
        self.assertTrue(diagnostics['reliable'])
        self.assertEqual(rows[2]['status'], 'PRESENT')
        self.assertIsNotNone(rows[2]['observed_center'])
        self.assertGreater(rows[2]['observed_center'][0], rows[2]['expected_center'][0] + 2)
        self.assertEqual(rows[3]['status'], 'NOT_VISIBLE')
        self.assertIsNone(rows[3]['observed_bbox'])

    def test_same_family_cannot_share_observation(self):
        candidate = {'bbox': [20, 20, 20, 20], 'center': [30, 30], 'rank': .75, 'family': 'bolt'}
        backup = dict(candidate, bbox=[40, 20, 20, 20], center=[50, 30], rank=.65)
        assignments = assign({1: [candidate], 2: [candidate, backup], 3: [dict(candidate, family='washer')]})
        self.assertEqual(assignments[2], backup)
        self.assertEqual(assignments[3]['family'], 'washer')


class AssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        location = Path(os.environ.get('CAD_DATA', 'AI_sample_CAD'))
        if not location.exists():
            raise unittest.SkipTest('Set CAD_DATA to the supplied dataset archive or directory')
        cls.dataset = Dataset(location)

    def test_clean_cad_only_results(self):
        expected = [set(), {10, 24}, set(), set(), {30, 31}]
        for sample, target in zip(self.dataset.samples, expected, strict=True):
            with self.subTest(sample=sample.key):
                report, *_ = run(self.dataset, sample)
                self.assertEqual(report['mode'], 'CAD-only')
                self.assertTrue(report['registration']['reliable'])
                self.assertEqual(sum(report['counts'].values()), 32)
                self.assertEqual({r['id'] for r in report['parts'] if r['status'] == 'ABSENT'}, target)

    def test_reference_is_explicit(self):
        sample = next(s for s in self.dataset.samples if 'TestImage2' in s.key)
        report, *_ = run(self.dataset, sample, True)
        self.assertEqual(report['mode'], 'reference-assisted')
        self.assertEqual(report['counts']['REVIEW_REQUIRED'], 2)

    def test_report_artifacts(self):
        report, cad, real, visuals = run(self.dataset, self.dataset.samples[1])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_report(root, report, cad, real, visuals)
            name = report['sample']
            self.assertEqual(json.loads((root/(name+'.json')).read_text())['counts'], report['counts'])
            self.assertEqual(len((root/(name+'.csv')).read_text().splitlines()), 33)
            with Image.open(root/(name+'.png')) as image:
                self.assertEqual(image.size, (1600, 1060))

    def test_dashboard_handler_in_process(self):
        handler = dashboard_handler(self.dataset)
        name = self.dataset.samples[1].key

        def request(path):
            class FakeClient:
                def makefile(self, mode, *args):
                    return BytesIO(f'GET {path} HTTP/1.0\r\n\r\n'.encode())
                def sendall(self, data):
                    output.write(data)
            output = BytesIO()
            handler.log_message = lambda *args: None
            handler(FakeClient(), ('127.0.0.1', 0), None)
            head, body = output.getvalue().split(b'\r\n\r\n', 1)
            self.assertIn(b'200 OK', head)
            return body

        self.assertEqual(len(json.loads(request('/api/samples'))), 5)
        report = request(f'/api/report?sample={name}&run=1')
        self.assertEqual(json.loads(report)['counts']['ABSENT'], 2)
        self.assertEqual(request(f'/api/export?sample={name}&format=json'), report)
        image = request(f'/api/panel?sample={name}&view=real')
        with Image.open(BytesIO(image)) as photo:
            self.assertGreater(photo.width, 400)
        self.assertIn(b'CAD-Guided Assembly Verification', request('/'))


if __name__ == '__main__':
    unittest.main()
