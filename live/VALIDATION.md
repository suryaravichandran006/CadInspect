# Verification record

Base revision `124a7bd`. The original dashboard, image engine and evaluation
files are unchanged. The audit found single-view initialization, short greedy
tracks, a custom neural decoder without shipped weights, and a wireframe with
no depth test. The original 29 tests passed before upgrading. The new test
suite contains 24 Python and 17 Node tests including the original tests.

## Reproduce on an ARM64 Mac

Use Python 3.11 in a virtual environment and Node 24 from the repo root.
Training and dense reconstruction dependencies are separate from the
original inspection requirements. The recorded run used NumPy 2.4.6,
OpenCV 5.0.0, SciPy 1.17.1 and Node 24.18.0.

```sh
python -m pip install -r live/requirements-training.txt -r live/requirements-dense.txt
CAD_DATA=/absolute/path/to/AI_sample_CAD python -m unittest -v test_inspect live.tests.test_enrol live.tests.test_dense live.tests.test_model
node --test live/tests/*.test.mjs
python -m live.tests.sequence data/live-check
node live/bench.mjs data/live-check frames.bin
node live/bench.mjs data/live-check compressed.bin data/live-check/keyframes.json
python -m live.dense data/live-check/keyframes.json data/live-check/surface.ply
python -m live.tests.quality data/live-check/keyframes.json
python -m live.tests.tracking
python -m live.measure_model
python -m live.measure_model CoreMLExecutionProvider
```

Use the quality command only on the generated stepped fixture. Its expected
surfaces are defined by that generator. Files in data/ are local and ignored.

## Model evidence

Training uses seed 314, 650 Adam updates of 12 patches, randomized overlap,
exposure, sensor noise and blur. The model uses four convolutions with
12, 12, 8 and 2 output channels. For retraining, first save your own changes.
The following commands regenerate the two models and GPU parameters.

```sh
python -m live.train
python -m live.pack_weights
```

For local labels, repeat `--pair photo.png ids.png` when training. Use aligned
8-bit masks with zero background and one nonzero ID per visible instance.
The optional mixed path samples labelled patches 75% of the time. It was
not used for the shipped weights. Always evaluate custom models independently.

[CPU profile](results/onnx.json) and [Core ML profile](results/coreml.json)
use five warm-ups, 100 procedural images from seed 5071 and 295 visible
instances with area at least 32 pixels. AP uses one class, confidence-ranked
one-to-one mask matches, 101 recall levels and IoU thresholds 0.50–0.95
in steps of 0.05. It is an in-repo implementation with no crowd annotations.
This split shares the generator with training. No physical accuracy follows.

| Export | Bytes | AP50 | AP | CPU median | Core ML request median |
|---|---:|---:|---:|---:|---:|
| FP32 | 9,533 | 78.76% | 66.53% | 0.623 ms | 0.255 ms |
| W8 | 3,381 | 80.48% | 67.44% | 0.644 ms | 1.207 ms |

Times cover profiled session.run only. ONNX Runtime reported Core ML alone
for FP32 and mixed CPU/Core ML execution for W8. This does not identify
the physical compute unit. Prefer FP32 on this Mac for latency and W8 for
compact distribution. Quantization covers weights, with floating activations.
The maximum absolute PyTorch versus FP32 ONNX difference on the export check
was 5.37e-7. SHA-256 hashes are in the profiles.

[Tracking](results/tracking.json) runs the W8 network and JS decoder on 120
generated frames at 15 Hz with three coloured objects, crossings, brightness,
blur, noise and a 26-frame disappearance. Of 334 visible observations the
tracker missed 25, produced 3 false positives and switched ID once at frame 60
(one-based). MOTA was 91.32%. Global identity F1 was 81.42% using maximum
one-to-one trajectory agreement over per-frame mask matches at IoU 0.5.
These are controlled sequences without independently filmed objects.

## Geometry

[Raw](results/current-raw.json) and [compressed](results/current-compressed.json)
runs use the pack classifier. Both accepted 87 of 96 poses and withheld all
four blank and five blurred frames. In the compressed run, translation p50/p95
was 0.21/0.55 mm and rotation p50/p95 was 0.15/0.41 degrees. The solver
relocalized at zero-based frame 27. These development sequences have limited
rotation and were used during tuning. Node throughput excludes display and
capture. The historical timing files are preserved separately.

[Dense scan](results/dense.json) used seven selected keyframes, five stereo
pairs and 180 landmark tracks. Two visits back to the first viewpoint passed
the revisit checks. Bundle adjustment reduced in-sample reprojection RMS
from 0.204 to 0.130 px. The result had 64,603 vertices and 119,541 faces.
Median and p95 vertex-to-finite-plane errors were 3.86 and 12.35 mm. Of
visible reference surface samples on a 2 mm grid, 88.51% were within 5 mm
of a mesh vertex. This is a coverage measure, not an engineering tolerance.
Dense sampling improved coverage but has higher median error than the sparse
estimate. The mesh is unsuitable for dimensional acceptance.

## Browser testing

```sh
npm install --prefix data/tools esbuild@0.28.2
python -m live.tests.replay data/live-check --esbuild data/tools/node_modules/.bin/esbuild
python -m live.tests.parity data/live-check/parity.html --esbuild data/tools/node_modules/.bin/esbuild --photos /absolute/path/to/AI_sample_CAD
open -a "Google Chrome" data/live-check/check.html
open -a "Google Chrome" data/live-check/mobile.html
open -a "Google Chrome" data/live-check/parity.html
```

The self-contained HTML checks embed the local test files and bundle the
same application and worker into a classic blob worker for file playback.
Keep parity.html private when using photos. Run each tab in the foreground.
The test checks pose loss and reacquisition, enabled exports and horizontal
overflow. It does not exercise actual camera permission or downloads.
The separate Playwright test in tests/browser.cjs exercises a served client
and log download. Local binding and headless Chromium were blocked here.
To run that path with the server from README active:

```sh
npm install --prefix data/browser playwright
data/browser/node_modules/.bin/playwright install chromium
NODE_PATH="$PWD/data/browser/node_modules" node live/tests/browser.cjs data/live-check
```

[Observed Chrome results](results/browser.json) on desktop, 400×300 WebM
input at 12 fps, 96 frames. Both replays completed with 87 poses. The pack
classifier at 1200 CSS pixels measured 16.1/22.1 ms p50/p95. The WebGL2
CNN at 390 CSS pixels measured 15.9/24.9 ms. The roughly 12 fps throughput
is source limited. The timer begins before createImageBitmap and ends after
synchronous canvas drawing. Sensor exposure, decode before callback and
physical display latency are excluded. No sustainable maximum is inferred.

The shader check compared 409,600 probability outputs on three generated
images and the five supplied photos against CPU W8 ONNX. Maximum absolute
difference was 7.75e-7 with zero threshold flips. The photos lack adjudicated
pixel masks. Agreement verifies execution only.

## Remaining release gates

- Record independent calibrated assemblies and video sessions under glare,
  low light, blur, repeated parts and occlusion. Measure physical pose and
  surface error against independent ground truth and score unseen instance IDs.
- Test Android and iOS camera selection, permissions, zoom, orientation,
  thermal stability, sustained memory and camera-to-display latency. Desktop
  narrow layout does not establish phone compatibility.
- Validate custom YOLO weights, browser ONNX WebGPU/WASM, long trajectories,
  fixture slip, large rotations and indistinguishable symmetric views. The
  bounded optimizer runs offline and cannot correct arbitrary global drift.
