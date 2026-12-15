# Live inspection plan and audit

Base 68c329d on main. The local export lacks Git metadata and differs in packaging,
README and evaluation artefacts. Compared the GitHub source against disk. The
loader, registration, decision code, renderer, loopback dashboard, web assets and
unit tests match. Both copies passed all 16 tests with CAD_DATA before changes.
The optional MobileNet experiment is an offline feature trial. There is no video,
mesh, intrinsic calibration, depth, mobile app or independently labelled sequence.
Do not promote visibility estimates to ground truth or infer metric scale from a stencil.

1. Isolate live code and outputs under live/. Keep the Python CLI, five-photo
   evaluation, baseline, optional reference mode and dashboard contract intact.
2. Build calibrated metric localization. Enrol photographed landmarks against an
   OBJ surface and use robust 2D–3D matching. Check outliers, cheirality,
   reprojection, loss and metric recovery before connecting capture.
3. Add bounded sparse mapping, parallax and reprojection gates, voxel fusion
   and relocalization against the immutable reference. Test pure rotation,
   known depth, reset and map reuse.
4. Train a compact per-pixel model for controlled fixtures, add an optional
   neural instance model, track masks one-to-one. Test separation, occlusion,
   expiry and invalid outputs. Keep inference local.
5. Integrate camera and replay with a single in-flight frame, calibrated
   wireframe, masks, map and exports. Exercise the actual browser pipeline
   where available. Measure synthetic geometry separately from video throughput.
6. Re-run original tests and publish on an isolated branch. Require real
   calibration, held-out video and Android/iOS profiling before release.
