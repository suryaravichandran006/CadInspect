"""Validate trained ONNX weights using the browser decoder and unseen procedural seeds."""
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from live.train import ROOT, SIZE, scene


def measure(path, provider='CPUExecutionProvider'):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.enable_profiling = True
    rng = np.random.default_rng(5071)
    timings = []
    with tempfile.TemporaryDirectory() as tmp:
        opts.profile_file_prefix = str(Path(tmp)/'profile')
        session = ort.InferenceSession(str(path), opts, providers=[provider])
        with (Path(tmp)/'eval.bin').open('wb') as f:
            for i in range(105):
                rgb, ids = scene(rng, SIZE)
                x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype('f')/255)
                start = time.perf_counter()
                masks = session.run(None, {'rgb': x})[0]
                elapsed = (time.perf_counter()-start)*1000
                if i >= 5:
                    timings.append(elapsed)
                    f.write(ids.tobytes())
                    f.write(masks.tobytes())
        profile = json.loads(Path(session.end_profiling()).read_text())
        providers = sorted({r['args']['provider'] for r in profile if 'provider' in r.get('args', {})})
        result = json.loads(subprocess.check_output(['node', str(ROOT.parent/'tests/ap.mjs'), f.name]))
        return dict(model=path.name, bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    requested=provider, observed=providers, runtime=ort.__version__,
                    latencyMsP50P95=np.percentile(timings, [50, 95]).tolist(), **result)


if __name__ == '__main__':
    import sys
    provider = sys.argv[1] if len(sys.argv)>1 else 'CPUExecutionProvider'
    print(json.dumps([measure(p, provider) for p in sorted(ROOT.glob('fixture*.onnx'))], indent=2))
