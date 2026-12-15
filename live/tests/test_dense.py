import base64
import unittest
import numpy as np

from live.dense import reconstruct, stereo


class StereoTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(229).integers(0, 255, (160, 192), dtype=np.uint8)
        self.mask = np.ones_like(self.image)
        self.K = np.array([[240., 0, 96], [0, 240, 80], [0, 0, 1]])
        self.A = (np.eye(3), np.array([0., 0., 400.]))

    def test_signed_horizontal_and_vertical(self):
        for axis in (0, 1):
            for sign in (-1, 1):
                t = self.A[1].copy()
                t[axis] = 20*sign
                second = np.roll(self.image, 12*sign, 1-axis)
                xyz, valid = stereo(self.K, self.A, (np.eye(3), t),
                                    (self.image, self.mask), (second, self.mask))
                self.assertGreater(valid.sum(), 5000)
                self.assertLess(abs(np.median(xyz[valid, 2])), .1)

    def test_mask_exclusion(self):
        B = np.eye(3), np.array([20., 0., 400.])
        _, valid = stereo(self.K, self.A, B, (self.image, self.mask),
                          (np.roll(self.image, 12, 1), self.mask*0))
        self.assertFalse(valid.any())

    def test_stationary_rejected(self):
        frame = dict(T=dict(R=np.eye(3).tolist(), t=self.A[1].tolist()),
                     gray=base64.b64encode(self.image).decode(), mask=None)
        data = dict(K=[240, 240, 96, 80], frames=[frame, frame],
                    size=[192, 160], bounds=[[-150, -150, 0], [150, 150, 0]])
        with self.assertRaisesRegex(ValueError, 'parallax'):
            reconstruct(data)
