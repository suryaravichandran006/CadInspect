"""End-to-end instance and association benchmark. Distinct targets cross, disappear and return."""
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def generate(i, rng):
    rgb = np.full((160, 160, 3), 86, np.float32)
    labels = np.zeros((160, 160), 'uint8')
    for obj, (colour, x, y) in enumerate([((203, 84, 40), 20+i, 60),
                                           ((42, 110, 217), 140-i, 64),
                                           ((56, 184, 67), 80+30*np.cos(i/20), 120)], 1):
        if obj == 3 and 30 < i < 57:
            continue
        cv2.circle(labels, (int(x), y), 15, obj, -1)
        rgb[labels == obj] = colour
    rgb *= .84+.2*np.cos(i/8)
    rgb += rng.normal(0, 4, rgb.shape)
    if i % 21 < 4:
        rgb = cv2.blur(rgb, (5, 1))
    return np.uint8(np.clip(rgb, 0, 255)), labels


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(731)
    session = ort.InferenceSession(str(root/'models/fixture-w8.onnx'), providers=['CPUExecutionProvider'])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'tracks.bin'
        with path.open('wb') as f:
            for i in range(120):
                rgb, ids = generate(i, rng)
                masks = session.run(None, {'rgb': rgb.transpose(2, 0, 1)[None].astype('f')/255})[0]
                f.write(ids.tobytes())
                f.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA).tobytes())
                f.write(masks.tobytes())
        subprocess.run(['node', root/'tests/tracking.mjs', path], check=True)
