# Problem statement 2 — positional and dimensional conformity

## Objective
Verify presence, identity, position, orientation and critical dimensions against the engineering CAD specification and associated tolerances. The supplied 2D renders alone do not contain sufficient information to measure arbitrary 3D dimensions in millimetres. The following design requires CAD geometry, camera calibration and a dimensional reference; it is proposed, not implemented in the prototype.

## Architecture

```mermaid
flowchart TD
    A[STEP CAD + BOM + tolerances] --> B[Geometry and datum extraction]
    C[Calibrated RGB / depth / stereo capture] --> D[Undistortion and image quality checks]
    B --> E[6D assembly pose from stable datums]
    D --> E
    E --> F[Pose-conditioned CAD rendering and visibility]
    D --> G[Independent observed-part detection and segmentation]
    F --> H[One-to-one component association]
    G --> H
    H --> I[Presence and identity]
    H --> J[Relative pose and dimensional measurement]
    I --> K[Uncertainty-aware tolerance decision]
    J --> K
    K --> L[Pass / fail / review + traceable evidence]
```

### Acquisition and registration
- Ingest STEP geometry with units, part IDs, nominal dimensions, engineering datums, GD&T requirements and tolerance revision. Use a controlled fixture, diffuse lighting, sufficient resolution and repeatable viewpoints.
- Calibrate intrinsic matrix and lens distortion with a traceable target. Recover camera-to-assembly transform using known 3D datum points and robust PnP, or use calibrated fixture extrinsics. Refine pose on stable structural geometry only; never align on suspect fasteners, because this could hide their displacement. Use held-out datum residuals and reject poor pose estimates.
- Render the CAD at estimated pose with depth, normals, instance IDs and occlusion visibility. Add views or flag unobservable parts.

### Independent observations and correspondence
- Prototype local edge/contrast verification can propose candidates; production uses instance segmentation, contour fitting and CAD-conditioned local learned descriptors. Train on domain-randomized synthetic renders and separately labeled real assemblies. Randomize illumination, pose, surface finish, occlusion and missing/wrong parts.
- Detect independently in a wider search area; do not force observed masks to the CAD mask. Associate observed candidates with CAD instances using appearance/type, projected distance and geometry in a gated Hungarian assignment, with unmatched expected and observed components. Avoid matching one detection to multiple identical parts. Preserve global identity ambiguity where appropriate.
- Distinguish ABSENT from MISPLACED: search for candidate components outside expected ROI. If an observed part is outside its tolerance window but correctly identified, flag MISPLACED. Extra components and wrong types require separate findings.

### Measurement
- For a known planar surface, rectify with a calibrated homography; convert coordinates to physical units using traceable planar scale or known geometry. Compare observed centres, hole diameters and planar dimensions to nominal values. Raw image pixels are not millimetres.
- For non-planar/3D features, use calibrated stereo, structured light or a suitable industrial depth scanner; use multi-view fusion and robust geometric fitting. Register point clouds to assembly datums, not independently to each suspect part. Estimate part translation and orientation relative to nominal assembly pose. Fit cylinders, planes, circles and other features; evaluate the specified GD&T in the datum frame. Shiny surfaces may require controlled lighting, polarization or a suitable metrology sensor.
- Translation deviation: norm of observed minus nominal centre in the datum frame. Orientation deviation: acos((trace(R_nominal^T R_observed)-1)/2), with numerical clipping and symmetry-aware equivalence. Dimension deviation: measured dimension minus nominal. Report axis-specific deviations when required by the engineering drawing.
- Propagate uncertainty from calibration, sensor noise, pose, segmentation and repeatability. For a symmetric tolerance ±T, PASS if |error| + U <= T; FAIL if |error| - U > T; otherwise REVIEW. U is a validated expanded uncertainty, not an arbitrary confidence score. Use engineering-specific tolerances and guard-band policy, not invented values.

### Output and auditability
Per-part record: CAD revision, part ID, view IDs, presence/identity status, measured coordinates, position and orientation residuals, dimension readings with units, tolerance source, uncertainty, final decision and evidence crops. Save calibration version, model/algorithm version, timestamp, operator disposition and configuration.

### Validation plan
- Build a blind labeled set across independent physical assemblies, sessions and camera poses. Include missing, swapped, displaced, dimensionally nonconforming and occluded parts; avoid leakage across near-duplicate images.
- Report per-part presence precision/recall/F1, missed-defect and false-reject rates, review/coverage rates, per-class and per-view breakdown. Assess wrong-part and misplaced-part confusion. Compare with the current deterministic baseline.
- Measure positional and dimensional MAE, signed bias, repeatability, measurement uncertainty, and tolerance-boundary decision errors against traceable reference instrumentation. Perform gauge repeatability and reproducibility studies. Report latency and failure modes.
- Use staged release gates: first controlled-view presence, then multi-view presence/identity, then calibrated positional inspection, then dimensional metrology after validation.

## Technical references
- Learning Local Descriptor for Comparing Renders with Real Images (2021): https://www.mdpi.com/2076-3417/11/8/3301
- Automatic Inspection of Aeronautical Mechanical Assemblies by Matching the 3D CAD Model and Real 2D Images (2019): https://www.mdpi.com/2313-433X/5/10/81
- OpenCV Camera Calibration and 3D Reconstruction: https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
- BOP benchmark: https://bop.felk.cvut.cz/
