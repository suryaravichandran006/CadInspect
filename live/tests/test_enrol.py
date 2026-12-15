import unittest
import tempfile
from pathlib import Path
import cv2
import numpy as np
from live.enrol import build, surface_depth, train


class Enrol(unittest.TestCase):
    def test_nearest(self):
        xyz = np.array([[0, 0, 2], [20, 0, 2], [0, 20, 2]])
        z = surface_depth(np.vstack([xyz*2, xyz]), [[0, 1, 2], [3, 4, 5]],
                          np.eye(3), np.eye(3), np.zeros(3), (12, 12))
        self.assertEqual(z[3, 3], 2)
        self.assertEqual(z[10, 10], 0)

    def test_build(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, mask = str(root/'image.png'), str(root/'mask.png')
            rgb = np.zeros((200, 300, 3), 'uint8')
            rgb[:, :150, 2] = 180
            cv2.imwrite(image, rgb)
            cv2.imwrite(mask, rgb[:, :, 2])
            obj = root/'a.obj'
            obj.write_text('v -100 -80 0\nv 100 -80 0\nv 0 80 0\nf 1 2 3\n')
            pairs = [[x, y, 0, x+150, y+100] for x in range(-80, 81, 40)
                     for y in range(-60, 61, 30)]
            pack = build(dict(K=[500, 500, 150, 100], pairs=pairs), obj, image, [(image, mask)])
            self.assertAlmostEqual(pack['T']['t'][2], 500, places=3)
            self.assertGreater(pack['lut'][63*64], 240)
            self.assertEqual(pack['lut'][0], 0)
            with self.assertRaises(ValueError):
                train([(image, image)])

    def test_calibration(self):
        from live.calibrate import estimate
        grid = (9, 6)
        board = np.zeros((54, 3), np.float32)
        board[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)*20
        K = np.array([[520., 0, 320], [0, 510., 240], [0, 0, 1]])
        views = [cv2.projectPoints(board, np.array([.03*i, -.25+.01*i, .1]),
                                   np.array([-100., -40., 400.+5*i]), K, None)[0]
                 for i in range(14)]
        config = estimate((640, 480), grid, 20, views)
        np.testing.assert_allclose(config['K'], [520, 510, 320, 240], atol=.02)
        with self.assertRaises(ValueError):
            estimate((640, 480), grid, 20, views[:4])
