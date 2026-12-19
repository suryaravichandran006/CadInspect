# CADInspect

**CAD-guided visual inspection, component verification and experimental live geometric reconstruction.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-Computer_vision-5C3EE8?logo=opencv) ![Status](https://img.shields.io/badge/Status-Prototype-blue)

[Method](#method) · [Install](#install) · [Assignment results](#assignment-results) · [Live inspection](#live-inspection)

A CPU-based inspection tool for the VizExperts AI Developer Intern assignment. It compares a CAD render and component masks with a photograph, reports each expected component's inspection status, and marks the expected locations of missing parts. [ARCHITECTURE.md](ARCHITECTURE.md) covers the proposed position, orientation and dimension verification system.

## Capabilities

| Capability | Implementation |
| --- | --- |
| Component verification | CAD mask decoding, edge registration, local shape and appearance checks |
| Inspection decisions | Present, absent, review required or not visible |
| Evidence | Annotated PNG, JSON and CSV outputs |
| Live inspection | Fixture CNN, persistent tracks, multi-view registration and overlays |
| Reconstruction | Offline dense mesh generation from selected keyframes |

## Architecture

```mermaid
flowchart TD
    CAD["CAD render and component masks"] --> IDs["Decode expected component IDs"]
    Photo["Assembly photograph"] --> Align["Stable-feature registration"]
    IDs --> Align
    Align --> ROI["Expected component regions"]
    ROI --> Check["Shape, edge, contrast and texture checks"]
    Check --> Decision["Per-component inspection status"]
    Decision --> Report["JSON / CSV / annotated PNG"]
    Camera["Live camera client"] --> Track["CNN and persistent tracking"]
    Track --> Pose["Multi-view registration"]
    Pose --> Mesh["Keyframe export / offline mesh"]
```

The dimensional conformity architecture in [ARCHITECTURE.md](ARCHITECTURE.md) is a proposal, not a validated industrial metrology implementation.

## Live engineering evidence

| Previously reported metric | Result |
| --- | ---: |
| FP32 fixture model AP50 | 78.76% |
| W8 fixture model size | 3,381 bytes |
| Generated tracking MOTA | 91.32% |
| Generated tracking identity F1 | 81.42% |
| Accepted generated-sequence poses | 87/96 |
| Dense mesh median surface error | 3.86 mm |

These results come from generated sequences and desktop replay, not independently filmed physical assemblies. The dense mesh is unsuitable for dimensional acceptance. See [full validation](live/VALIDATION.md) for hardware, methodology and reproduction commands.

## Method

The tool decodes component IDs from the masks, aligns CAD to the photo using edges on stable assembly features, and evaluates each expected location using shape, edges, contrast and texture. It reports present, absent, review required, or not visible. Reference-assisted mode separately compares appearance against the supplied reference photograph when one is paired with the sample.

## Install

Run from the repository root. Python 3.11 is recommended and was used for verification.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Try it with synthetic data

```bash
python make_demo.py data/demo
python inspect_parts.py data/demo --out results/demo
python dashboard.py data/demo
```

The demo includes a bolt-present image and a bolt-removed image. Open [http://127.0.0.1:8765](http://127.0.0.1:8765) for the dashboard. The CLI writes JSON, CSV and annotated PNG outputs.

## Set up the assignment dataset

Use the original VizExperts file supplied through the assignment channel. Authorized reviewers can obtain it from the original assignment distribution or request it from the organizer. Place the archive at `data/assignment.zip`. Keep the original folder layout and filenames within the archive. An extracted directory containing the same files can be used in place of the ZIP.

```bash
python inspect_parts.py data/assignment.zip --out results
python inspect_parts.py data/assignment.zip --out reference_results --reference
python dashboard.py data/assignment.zip
```

The loader accepts the supplied legacy `FG/BG/Mask/0000` layout and generic groups named `*_CAD.png`, `*_Real.jpeg`, `*_Mask.png` and `*_PartNamesToPixelMap.json`. The input archive, original image-derived outputs and submission PDF are distributed separately to authorized reviewers.

## Assignment results

| Sample | Present | Absent | Review required | Not visible |
|---|---:|---:|---:|---:|
| Case 1 · BG_00.png | 14 | 0 | 0 | 18 |
| Case 1 · BG_00_TestImage.png | 12 | 2 | 0 | 18 |
| Case 1 · BG_00_TestImage2.png | 14 | 0 | 0 | 18 |
| Case 1 · BG_00_TestImage3.png | 13 | 0 | 1 | 18 |
| Case 2 · BG_00.png | 6 | 2 | 0 | 24 |

All counts above use CAD-only mode. On Case 1 TestImage2, the separate reference-assisted run reported 12 present, 0 absent, 2 review required and 18 not visible. The components at the flagged mount appear to remain installed, but their appearance differs from the reference. See [assignment counts](evaluation/assignment_counts.csv) and [evaluation notes](evaluation/README.md).

## Test and evaluate

```bash
python -m unittest -v
CAD_DATA=data/assignment.zip python -m unittest -v
python evaluate.py data/assignment.zip --out evaluation/reproduced
```

The first command runs the synthetic tests. Setting `CAD_DATA` also enables four dataset regression tests. The optional MobileNet feature trial uses matching Torch and TorchVision versions and the official `mobilenet_v3_small-047dcff4.pth` checkpoint. Pass the local checkpoint with `--mobilenet-weights`; the main tool needs neither package nor weights.

## Rebuild the submission locally

After setting up the authorized dataset, install the optional PDF dependencies and generate the inspection evidence:

```bash
python -m pip install reportlab pypdf
mkdir -p submission_media
CAD_DATA=data/assignment.zip python -m unittest -v > submission_media/test_results.txt 2>&1
python evaluate.py data/assignment.zip --out submission_media/evaluation
python prepare_submission.py data/assignment.zip --results submission_media/results --media submission_media/media --comparison-part 24 --comparison-samples case1_BG_00 case1_BG_00_TestImage2
python inspect_parts.py data/assignment.zip --out submission_media/reference_results --reference
python build_final_submission.py --run submission_media
```

## Limitations

Registration assumes similar viewpoints and visible stable assembly features. It supports bounded translation, rotation and scale. The supplied images were used for development and evaluation, and performance on unseen assemblies has no independent validation. Millimetre measurements require calibration and scale.

## Live inspection

[Run the camera client](live/README.md) or [reproduce its benchmarks](live/VALIDATION.md).
The live client supports a bundled fixture CNN, persistent image tracks, calibrated
multi-view CAD registration, shaded overlays and keyframe export. The Mac tool
builds a dense mesh offline. The measured results cover generated sequences and
desktop replay. Physical inspection accuracy and mobile performance remain open.

---

[Portfolio](https://suryaravichandran006.github.io/Portfolio/)
