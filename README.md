# Fetal Head Circumference Measurement from Ultrasound (HC18)

PyTorch project for segmenting the fetal skull in 2D ultrasound scans, estimating head circumference in millimeters, and flagging unreliable predictions using Test-Time Augmentation (TTA).

![Clean vs shadowed scan prediction](demo_results.png)

## What This Repo Does
1. **Preprocessing & Subject-Wise Split:** Converts hollow ellipse annotations from the HC18 dataset (999 scans) into filled binary masks (`384x256`) and splits them 70/15/15 by `subject_id` so frames from the same fetus never leak across train, validation, and test sets.
2. **Model Comparison:** Trains a lightweight `MobileNetV2` U-Net (`small.pt`) and a `ResNet34` U-Net (`large.pt`) using Dice loss.
3. **Circumference Calculation:** Extracts the largest predicted contour, fits an ellipse (`cv2.fitEllipse`), scales the axes back to original image dimensions using `pixel_size (mm)`, and computes perimeter via Ramanujan's formula.
4. **TTA Reliability Check:** Runs inference across 3 views (original, horizontal flip, and `1.15x` brightness) and checks pairwise Dice overlap. Scans with agreement below `0.92` are flagged for manual review.

## Test Set Results (154 Held-Out Scans)

| Test Condition | MobileNetV2 MAE | MobileNetV2 Flagged | ResNet34 MAE | ResNet34 Flagged |
| :--- | :---: | :---: | :---: | :---: |
| **Clean** | 2.48 mm | 0.6% | **1.81 mm** | 0.0% |
| **Gaussian Blur** | 3.40 mm | 3.2% | **2.41 mm** | 2.6% |
| **Acoustic Shadow** | 7.79 mm | 14.9% | **3.95 mm** | 10.4% |
| **Heavy Noise ($\sigma=35$)** | 27.33 mm | 43.5% | 73.05 mm | 7.1% |

### Notes & Limitations
- `ResNet34` achieves lower error on clean scans (`1.81 mm` MAE) and holds up significantly better under partial acoustic shadows (`3.95 mm` vs `7.79 mm` for `MobileNetV2`).
- Under heavy Gaussian noise ($\sigma=35$), both models degrade because they were trained strictly on clean scans. Notably, `ResNet34` fails consistently across all 3 TTA views, producing overconfident errors (`7.1%` flagged)—highlighting the need for speckle/noise augmentations or a pre-inference SNR quality gate.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   
2. Download `large.pt` (and optionally `small.pt`) from the Releases tab on this repository and place them in this folder.

   
3.Run inference or explore the training and evaluation pipeline in the notebook/script.

