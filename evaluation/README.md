# Evaluation

The supplied archive contains five photographs from two test cases. Each lists 32 component IDs. The photographs were used during development and lack an independently adjudicated set of component labels.

## Reproduction

Run `python evaluate.py data/assignment.zip --out evaluation/reproduced` after following the dataset setup in the [README](../README.md). The benchmark performs one CAD-only run per photograph in a single process. It measures load, registration and inspection, excluding image rendering and report writes. The engine-only time excludes dataset loading.

- Host: Apple Silicon ARM64 MacBook Air (M5), macOS 27.3, build 26C5047e.
- Software: Python 3.11.16, OpenCV 5.0.0, NumPy 2.4.6, Pillow 12.3.0.
- Trials: five, one per original photograph. Median load and inspection: 572.5 ms. Median engine-only: 276.3 ms.
- All 16 automated tests passed. Component decisions reproduced in both modes, including two reference-assisted reviews on Case 1 TestImage2.
- Prior median load and inspection: 567.5 ms. The rerun differed by +5.0 ms with no verdict changes.

[Assignment counts](assignment_counts.csv) derives from the rerun JSON and CSV reports. [Per-photo timings](clean_comparison.csv) and [raw benchmark summary](metrics.json) give measured timings.

## Stress and feature tests

Five photographs each underwent photometric, geometric and occlusion changes: brightness, contrast, gamma, noise, blur, rotation, translation, scale and partial occlusion. Each repeatability count compares a perturbed verdict to the same method's clean verdict on shared clean-visible slots. The occlusion target is scored separately. The CAD inspection method kept 567/571 decisions, compared with 413/571 for the baseline.

The optional MobileNetV3-Small trial compared 58 CAD and photo crop pairs. Similarity scores for present and absent groups overlapped. The group labels came from clean inspection outputs, so the trial did not establish an independently validated accuracy improvement. The released method uses geometric and appearance features.
