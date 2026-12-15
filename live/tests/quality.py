"""Measure the generated stepped fixture. Never pass physical captures for scoring here."""
import json
import sys
from pathlib import Path

import numpy as np
from live.dense import reconstruct


def quality(path):
    data = json.loads(Path(path).read_text())
    p, faces, report = reconstruct(data)
    x, y, z = p.T
    base = np.linalg.norm([np.maximum(abs(x)-175, 0), np.maximum(abs(y)-120, 0), z], axis=0)
    top = np.linalg.norm([np.maximum(abs(x-22.5)-72.5, 0), np.maximum(abs(y-5)-60, 0), z+38], axis=0)
    errors = np.minimum(base, top)
    from scipy.spatial import cKDTree
    v, u = np.mgrid[-119:120:2, -174:175:2]
    depth = np.where((u>=-50)&(u<=95)&(v>=-55)&(v<=65), -38, 0)
    distances = cKDTree(p).query(np.column_stack([u.ravel(), v.ravel(), depth.ravel()]))[0]
    report.update(visibleSurfaceWithin5mm=float(np.mean(distances <= 5)),
                  vertexErrorMmP50P95=np.percentile(errors, [50, 95]).tolist())
    assert np.isfinite(p).all() and faces.min() >= 0 and faces.max() < len(p)
    assert len(p)>1000 and np.median(errors)<10
    return report


if __name__ == '__main__':
    print(json.dumps(quality(sys.argv[1]), indent=2))
