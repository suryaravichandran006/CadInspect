import unittest

import numpy as np
import onnx
import onnxruntime as ort

from live.pack_weights import pack
from live.train import ROOT, scene


class Models(unittest.TestCase):
    def test_gpu_parameters_are_current(self):
        self.assertEqual(pack(ROOT/'fixture-w8.onnx'), (ROOT/'kernels.mjs').read_text())

    def test_weight_quantization(self):
        x, _ = scene(np.random.default_rng(79), 160)
        rgb = x.transpose(2, 0, 1)[None].astype('f')/255
        results = []
        for name in ['fixture.onnx', 'fixture-w8.onnx']:
            path = ROOT/name
            onnx.checker.check_model(str(path))
            m = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
            result = m.run(None, {'rgb': rgb})[0]
            self.assertEqual(result.shape, (1, 2, 160, 160))
            self.assertGreater(float(result.std()), .1)
            results.append(result)
        self.assertLess(float(abs(results[0]-results[1]).mean()), .02)
