# CADInspect Live

An experimental, object-relative camera tracker for one rigid assembly. Use the
original dashboard for part verdicts. This client estimates where to draw the mesh,
tracks independent image regions and reconstructs a sparse cloud. It makes no
dimensional pass/fail decisions.

## Run on Apple Silicon

From the repository root, use Python 3.11, the project's requirements and Node
24. The fixture classifier and geometry need no downloaded weights or JS packages.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m live.tests.sequence data/live-check
node live/bench.mjs data/live-check
node live/bench.mjs data/live-check compressed.bin
python -m http.server 8787 --bind 127.0.0.1 --directory live
```

Open [the local client](http://127.0.0.1:8787/). Select
`data/live-check/pack.json` and `data/live-check/replay.webm` in the pack and
recording fields, leave the optional model empty, then play. Toggle the wireframe,
masks and points. A blank interval should clear the overlay. Export the cloud as
ASCII PLY in millimetres and the latest 3,600 processed frames as JSON. Starting
a source clears the previous scan. The generator writes about 115 MB. VP9 and
MPEG-4 encoding depend on the local OpenCV build. Use a browser-supported codec.
If the MPEG-4 writer is unavailable, only run the raw benchmark.

For Android Chrome or iOS Safari, serve the static client from a trusted HTTPS
origin. Deploy only index.html, style.css, README.md, the runtime modules and
optional vendor files. Keep packs, photos, weights and reports off the web root.
Require camera permission, module workers, createImageBitmap, transferable
ImageData and OffscreenCanvas 2D. Select a pack for that precise camera and
leave Recording empty. The app requests the rear camera and stops on page hide.
Check the actual lens before using results. Browser selection is a preference.
Reject changes in zoom, stabilization crop, device orientation or lens. The app
checks aspect ratio but cannot detect every crop or optical change.

## Enrol a real assembly

1. Lock the fixture, focus, resolution and camera mode. Capture at least 12
   sharply focused checkerboard frames, including corners and tilted views.
   Use inner corner counts and measured square pitch. A low training RMS alone
   cannot establish calibration accuracy. Check independent views too.
2. Export a triangulated OBJ in millimetres with positive one-based indices,
   up to 25,000 triangles and 75,000 vertices. The built-in display draws every
   triangle edge, including hidden edges. Simplify dense models first.
3. In the JSON from calibration, populate `pairs` with at least nine well-spread
   stable datums. Each row is [X,Y,Z,u,v] in mesh millimetres and original
   distorted reference pixels from the top left. Use multiple depths where
   possible. Keep suspected defective parts out of the datum set.
4. Supply a well-lit photo and a matching binary training mask with target
   pixels white and surrounding pixels black. Repeat --train with different
   labelled lighting conditions. Omit --train for geometry-only operation.
   Keep recorded inspection video separate from training imagery.

```sh
python live/calibrate.py 9 6 20 data/camera.json data/board/*.png
# Fill in pairs before enrolment.
python live/enrol.py data/camera.json data/assembly.obj data/reference.png \
  data/pack.json --train data/reference.png data/foreground.png
```

The generated sequence includes an example config, OBJ, image and mask. A
pack embeds a grayscale reference and recoverable geometry. Handle it like
source CAD. The original assignment provides 2D stencils and photos only.
It cannot supply the required metric geometry or calibration.

## How it works

- Enrolment uses OpenCV PnP with RANSAC and LM refinement after undistortion.
  It requires at least eight inliers and 75% consensus, with at most 2 px
  inlier RMS. A software depth buffer assigns reference features to the nearest
  visible mesh surface. The longest image side is capped at 640 pixels.
- At runtime a worker processes one frame at a time. The supplied frame and
  overlay are presented together. A precomputed Brown–Conrady lookup corrects
  distortion before masking and geometry. The classifier learns balanced
  foreground/background chromaticity histograms with smoothing and stores a
  4 KiB 8-bit posterior table. Connected components separate disjoint masks.
  Similar-coloured backgrounds and touching parts can cause false merges.
- Optional neural masks replace the classifier. Both paths track up to 96
  retained tracks with velocity prediction, class-gated greedy IoU assignment
  and 750 ms expiry. Missing tracks do not generate guessed masks. Overlaps,
  crossings and prolonged loss can switch IDs. No persistent re-identification.
- Grid corners, binary patch descriptors, a distance ratio and unique current
  observations supply 2D–3D correspondences. Seeded six-point RANSAC samples
  use iterative calibrated PnP, a 3 px inlier gate, spatial checks, at least
  nine inliers and RMS below 2.2 px. With masks, one instance must account
  for at least 70% of support. Green ID text identifies this frame's match.
  The algorithm assumes one target and can switch between identical copies.
- T maps object coordinates to camera coordinates with X right, Y down and Z
  forward. Camera position is -Rᵀt. Each frame attempts absolute registration
  against the immutable view to correct drift. Relative mode carries 3D
  inliers and repeatedly observed map landmarks for up to 12 frames. Loss
  hides the pose, drops the keyframe and requires fresh registration.
  This is bounded object-centric mapping. It lacks room-scale loop closure,
  global bundle adjustment, IMU fusion and arbitrary-view initialization.
- Only absolute poses contribute depth. After camera-centre motion exceeds
  4.5% of origin depth, up to three later observations match a keyframe.
  Normalized patch correlation and subpixel refinement precede closest-ray
  triangulation. Require positive depth, about 2° minimum parallax and under
  1.5 px residual in both images. A padded CAD bounding box limits background.
  Average points in voxels of width max(0.1 mm, CAD diagonal/180), capped at
  12,000 cells. No mesh vertices are inserted into the scan. Depth is sparse,
  conditioned on CAD localization and unsuitable for independent metrology.
  ICP is deliberately excluded because matching the reconstruction back to
  its own prior can hide deviations. Dense depth and ICP remain future work.

## Optional neural runtime

Supply a trusted, licensed YOLOv8-seg ONNX export trained for your actual
object classes. Export a fixed batch of one, 320×320 RGB, FP32 input/output,
no built-in NMS. One output is [1,4+C+M,2100], the other [1,M,80,80].
The decoder uses 0.5 class confidence, 0.55 class-wise NMS and positive
prototype logits within each box. It keeps up to 16 masks. Use one local
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html)
distribution for JS and WASM. For example, from the repository root:

```sh
npm install --prefix data/ort --save-exact onnxruntime-web@1.22.0
mkdir -p live/vendor
cp data/ort/node_modules/onnxruntime-web/dist/*.mjs live/vendor/
cp data/ort/node_modules/onnxruntime-web/dist/*.wasm live/vendor/
```

Select the model before starting. The worker attempts WebGPU and falls back
to single-thread WASM. The backend label indicates the selected provider,
not measured GPU utilization. The quantized component is the fixture classifier.
The neural network is not quantized here. Runtime installation, hardware
acceleration, learned neural weights and model accuracy remain unverified.

## Reproduction and evidence

```sh
CAD_DATA=/absolute/path/to/AI_sample_CAD python -m unittest -v test_inspect live.tests.test_enrol
node --test live/tests/*.test.mjs
# Optional browser integration, with the local server running
npm install --prefix data/browser playwright
data/browser/node_modules/.bin/playwright install chromium
NODE_PATH="$PWD/data/browser/node_modules" node live/tests/browser.cjs data/live-check
```

The original 16 tests and three new Python tests passed along with ten Node
tests. The worker test substitutes an in-memory canvas. Browser startup and
loopback binding were denied in the managed session. The browser test is
provided but unexecuted end to end. No physical phone or assembly was tested.

Measurements below are from one ARM64 Mac run using Node 24.18 and OpenCV
5.0. The 96 generated 400×300 frames show one textured stepped target at
12 Hz with limited viewpoint change. The classifier was trained on the
synthetic reference and this sequence informed threshold choices. The second
run decodes the same frames after MPEG-4 compression. See the recorded
[raw](results/frames.json) and [compressed](results/compressed.json) results.

| Metric | Raw | Compressed |
|---|---:|---:|
| Clear frames localized | 81/81 | 81/81 |
| Partially covered frames localized | 6/6 | 6/6 |
| Fully covered frames reporting pose | 0/4 | 0/4 |
| Blurred frames localized | 0/5 | 0/5 |
| Translation error p50 / p95 (mm) | 0.17 / 0.41 | 0.21 / 0.55 |
| Rotation error p50 / p95 (degrees) | 0.13 / 0.26 | 0.15 / 0.41 |
| Foreground IoU | 99.98% | 90.51% |
| Fused points | 249 | 115 |
| Point-to-surface p50 / p95 (mm) | 2.15 / 6.47 | 2.98 / 8.86 |
| Processing p50 / p95 (ms) | 3.38 / 5.45 | 3.27 / 5.70 |
| Compute-only frames/s | 268.9 | 270.3 |
| Peak Node RSS (MiB) | 114.4 | 118.5 |

Processing covers segmentation through pose and mapping. It excludes decoding,
capture, UI, transfer, optional rectification and neural inference. FPS is
frames divided by summed processing time. Pose error uses the 87 accepted
frames, translation-vector distance and relative rotation angle. Both runs
recovered on frame 27, the first clear frame after full occlusion. The IoU
is the average union-mask IoU on nonblank frames. A single target cannot
establish multi-object tracking accuracy. Reconstruction uses one-way distance
to the two finite reference planes and does not measure completeness.

Before any production use, hold out assemblies, lenses and capture sessions.
Measure independent pose and depth against external ground truth, mask AP,
ID switches and recovery time for multiple crossing targets. Test glare,
low contrast, motion, partial coverage, repeated geometry and wrong objects.
Record camera-to-display latency, sustained FPS, dropped frames, thermal
throttling and memory for each device and provider. Require engineering
tolerances and independent acceptance criteria before making inspection claims.
