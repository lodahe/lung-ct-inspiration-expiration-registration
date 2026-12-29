# Lung CT inspiration–expiration registration (TLC → FRC)

Landmark-based evaluation of our lung CT registration pipeline, which maps a full-inspiration scan
(TLC, total lung capacity) onto an expiration scan (FRC, functional residual capacity).
It reproduces the registration step of our in-house tool **TLC2FRC_Mapper** (rigid airway ICP +
elastix B-spline) on public breath-hold CT pairs with expert landmarks, and reports the
**target registration error (TRE)**.

Goal: mean TRE of about **1 mm**, the level of strong methods on DIR-Lab COPDGene.

## Pipeline

Fixed image = TLC, moving image = FRC, as in TLC2FRC_Mapper. No affine step (affine is a later ablation).

1. **Segmentation** with [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (automatic, cached):
   - `lung_vessels` task → airway tree (used by the rigid step)
   - `trunk_cavities` task → `thoracic_cavity` ∪ `mediastinum` = registration mask
2. **Main airway tree**: airway surface by marching cubes (σ = 0.6). The main carina and the two
   main-bronchus ends are found on the airway skeleton; a split counts as the carina only if both
   subtrees are lung-sized (the smaller holds ≥ 20 % of the larger), so side branches and edge
   artefacts on the trachea are skipped. The trachea end is the end of the airway with the larger
   single cross-section. The trachea is trimmed to 90 % of the shorter trachea above the carina.
3. **Rigid**: point-to-point ICP between TLC and FRC main-tree surface points, started from the 3 points
   (carina, left end, right end). 1000 iterations / 1000 landmarks / 0.01 mm. Written as an elastix
   `EulerTransform` centred at the TLC carina.
4. **Deformable**: elastix 5.0.1, the tool's parameters: B-spline 16 mm grid, Mattes MI (32 bins),
   4 resolutions, 500 iterations, 2048 random samples, ASGD. Rigid result as `-t0`, thoracic masks as `-fMask` / `-mMask`.
5. **Evaluation**: TLC landmarks inside the TLC mask are mapped with transformix and compared with the
   FRC landmarks. TRE (mean, std, P95, max) is reported before registration, after rigid, and after deformable.

Images are passed to elastix as MetaImage with origin 0 and identity direction (mm = voxel × spacing),
exactly like the tool.

## Repository layout

```
notebooks/
  01_CTBD_data_setup.ipynb             # download + standardise datasets (CPU runtime)
  02_CTBD_registration_baseline.ipynb  # segmentation, registration, TRE (GPU only for new segmentations)
  07_CTBD_keypoint_corrfield.ipynb     # corrField keypoint correspondences + TRE (L4 GPU)
  08_CTBD_keypoint_elastix.ipynb       # elastix B-spline + corrField keypoint term (CPU)
  09_CTBD_landmark_check.ipynb         # flag reference landmarks inconsistent with their neighbours (CPU)
  10_CTBD_motion_analysis.ipynb        # what changes between TLC and FRC: lung, lobe, local, airways (CPU)
  11_CTBD_training_pairs.ipynb         # collect Lung250M-4B training pairs and their breathing level (CPU)
  12_CTBD_pack_training_data.ipynb     # one small file per pair: 4 mm scan, breathing level, measured motion (CPU)
  13_CTBD_train_motion_model.ipynb     # TLC + breathing level -> deformation field, scored on DIR-Lab (GPU)
  14_CTBD_review_part1.ipynb           # method review on 22 cases: carina-aligned, rigid, thoracic/lung mask, affine (CPU)
  15_CTBD_review_lung_tlc_only.ipynb   # same review, lung mask on TLC only, 21 cases (CPU)
  16_CTBD_review_controls.ipynb        # control experiments: mask x grid x keypoints, corrField, 19 cases (CPU)
  17_CTBD_review_kp8_copd2_copd5.ipynb # kp8_thor on the two cases left out of 16 (CPU)
src/
  ctbd_core.py                         # registration core (port of TLC2FRC_Mapper step 0)
  ctbd_controls.py                     # control experiments of notebook 16
  ctbd_keypoint.py                     # corrField driver, 1 mm lung grid, mapping to FRC mm
  ctbd_motion.py                       # motion models, motion code, airway branch changes
  ctbd_model.py                        # training data, average-motion baseline, 3D U-Net
  ctbd_review.py                       # method review: combined dataset, carina alignment, runs, summary
tests/
  test_synthetic.py                    # synthetic end-to-end check with real elastix
  test_motion.py                       # motion analysis on fields with a known answer
  test_model.py                        # data packing, baseline and network on known answers
  test_review.py                       # runs notebooks 14 to 17 on synthetic cases with real elastix
```

Notebooks are numbered in run order. Each one ends with a cell that saves Drive and stops the Colab runtime.

## Datasets (not included)

| Dataset | Cases used | Landmarks | Access |
|---|---|---|---|
| [DIR-Lab COPDGene](https://med.emory.edu/departments/radiation-oncology/research-laboratories/deformable-image-registration/) | copd1–copd10, breath-hold inspiration/expiration | 300 per case | request form, then password-protected download; zips placed by hand |
| [Lung250M-4B](https://github.com/multimodallearning/Lung250M-4B) | 15 validation pairs with images in `imagesTs` (054–056, 094, 097, 114–123) | 79–100 per case | public share, downloaded by notebook 01 |

EMPIRE10 and the COPDgene cases of Lung250M are skipped (no public landmarks or images in `imagesTs`).

All cases are stored in one voxel orientation, **LPS** (x → patient left, y → posterior, z → head), the
convention TLC2FRC_Mapper assumes. Notebook 01 converts every dataset (DIR-Lab is LPI, Lung250M-4B is RAS)
and converts landmarks and cached segmentations with it; the original grid is kept in `meta.json` and the
original landmarks in `landmarks_orig.csv`.

DIR-Lab `.img` notes (handled in notebook 01): int16, values stored as HU + 1024 with −2000 outside the
scan circle, slice 0 = top of the chest. Wrong HU or head–foot orientation makes TotalSegmentator label the lungs as abdomen.

### Folder organisation (Google Drive: `MyDrive/CTBD_Registration_Eval/`)

```
CTBD_Registration_Eval/
├─ data/
│  ├─ raw/<dataset>/                 original downloads, never modified
│  │   ├─ dirlab_copdgene/copd*.zip
│  │   └─ lung250m4b/imagesTs.zip, lms_validation.pth
│  ├─ extracted/<dataset>/           unpacked files
│  └─ cases/
│     ├─ index.csv                   one row per case (read by notebook 02)
│     └─ <dataset>/<case>/
│        ├─ tlc.nii.gz               fixed image (int16 HU)
│        ├─ frc.nii.gz               moving image
│        ├─ landmarks.csv            tlc_x,tlc_y,tlc_z,frc_x,frc_y,frc_z in mm (0-based LPS voxel × spacing)
│        ├─ landmarks_orig.csv       landmarks in the original voxel order
│        └─ meta.json                spacing, shape, orientation, original grid, landmark count, initial TRE, source
├─ seg/<dataset>/<case>/{TLC,FRC}/   TotalSegmentator outputs (cache)
├─ results/
│  ├─ tre_summary.csv                one row per case
│  └─ <dataset>/<case>/              transforms, parameter files, elastix log,
│                                    landmarks_tre.csv, qc_main_airway.png
├─ params/RegistrationParameters.txt optional override of the elastix parameters
└─ tools/elastix-5.0.1-linux.tar.bz2
```

## How to run

1. Put the 10 DIR-Lab COPDGene zips in `data/raw/dirlab_copdgene/`.
2. Run `01_CTBD_data_setup.ipynb` on a **CPU** runtime. It downloads Lung250M-4B and writes `data/cases/`.
3. Run `02_CTBD_registration_baseline.ipynb`. Use a GPU runtime (L4 preferred) only when cases still
   need TotalSegmentator; when `seg/` is complete, a CPU runtime is enough. Set `CASES` to re-run
   selected cases; their rows in `tre_summary.csv` are replaced, the others are kept.

Local check of the core (needs elastix 5.0.1):

```
ELASTIX_DIR=/path/to/elastix-5.0.1-linux python tests/test_synthetic.py
```

## Keypoint registration (towards ~1 mm)

The best published DIR-Lab COPDGene results (Rühaak et al. 2017, IEEE TMI, Table I) are 0.82 mm
(corrField keypoints + dense NGF/curvature registration), 0.96 mm (isoPTV), 1.03 mm (LDDMM) and
1.08 mm (corrField alone). They find large motion by a discrete search at keypoints, deform inside the
lungs only, use MIND/NGF similarity and a fine final resolution.

- `07` runs corrField ([Lung250M-4B code](https://github.com/multimodallearning/Lung250M-4B), pinned,
  Apache-2.0) after our rigid ICP + affine (from `05`), on a 1 mm grid over the TLC lungs, and reports
  TRE of the corrField field. It starts with a synthetic self-test of the coordinate chain.
- `08` adds the keypoint pairs to the tool's elastix B-spline as `CorrespondingPointsEuclideanDistanceMetric`
  (thoracic mask 16 mm grid, and lung mask 8 mm grid).

## Motion analysis (what changes between TLC and FRC)

`10` takes the `kp8_lung` fields from `08`, removes the rigid airway ICP (patient position), and explains the
remaining motion by one affine, five lobe-rigid motions, five lobe affines, or the full field. Each model is scored
on the manual landmarks. It also reports airway branch changes (length, direction, branching angle), where local
motion remains, and, leave-one-out, how many numbers a motion code needs for an unseen patient. The fields are
saved on a 4 mm grid as training targets. Results go to `results/motion/`.

Result (25 cases, mean landmark error in mm): airway-rigid only 12.5, one affine 5.6, lobe affines 3.3, full field 1.7.
The airway ICP leaves a lung-wide tilt of up to 16 degrees, so training targets should have the lung pose removed
(`ctbd_motion.remove_lung_pose`). Only 5 of the 15 non-DIR-Lab pairs change lung volume by more than 18 %; `11` collects
more pairs from the Lung250M-4B training images into `data/train_cases/` and measures each pair's breathing level
(FRC / TLC lung volume), the second input of the planned model.

## Motion model (TLC + breathing level → deformation field)

`12` packs each pair into `data/model_inputs/<case>.npz` (scan on a 4 mm grid, level, points with their measured motion, lung pose removed).
The public pairs use the correspondences that come with Lung250M-4B (`corrfieldTr.zip`), checked against both lung masks and
against their neighbours; pairs with more than 15 % inconsistent points are left out. `13` trains
`field = (1 − level) × (average motion + correction from the scan)` with 5-fold cross-validation. DIR-Lab is test-only.
Results go to `results/model/`.

Lung250M-4B cases 114–123 are stored turned by 180° about the head–foot axis (their original headers do not match the image, so notebook 01
could not correct it). `13` turns them back on loading. TLC and FRC are turned together, so their TRE is still valid, but left/right and
front/back labels in earlier analyses (03, 10) are unreliable for these 10 cases.

Before training (DIR-Lab, cubic fields fitted to correspondences, true level given, lung pose removed; mean field error): no motion 12.1 mm,
average motion scaled by the level 6.9 mm (the same with 15 or with 86 training pairs), a cubic field fitted to each patient's own motion 3.4 mm.
More pairs do not improve the average, so any further gain has to come from the individual scan.

First training run (2026-12-27, 93 training pairs, true level given, lung pose removed; mean field error in mm):

| Method | Cross-validation (93) | DIR-Lab test (10) |
|---|---|---|
| no motion | 8.40 | 12.10 |
| average motion × (1 − level) | 4.96 | 6.84 |
| network, lung shape only | 4.79 | **6.17** |
| network, CT | 4.97 | 6.73 |

The networks overfit (training error keeps falling after about 1,500 of 3,000 steps, the error on unseen patients does not), and the CT
adds nothing over the lung shape. On DIR-Lab, a wrong level of 0.05 costs 0.1–0.3 mm and of 0.10 costs 0.6–1.1 mm (CT network).

## Method review (22 cases)

`14` is part 1 of a review that runs every method again on one combined dataset, `data/ctbd22/` (written by the notebook):
DIR-Lab COPDGene (10), and from Lung250M-4B L2R-LungCT (054–056), TCIA-Ventilation (094, 097) and TCIA-NLST
(114, 115, 116, 119, 121, 122, 123). The NLST cases are turned back by 180° (images, masks and landmarks), and a check that
the heart lies in front of the lung centre stops any case with a wrong orientation.

- **No registration** is no longer corner alignment. TLC is shifted so that its main carina (lower end of the trachea, found on
  the airway skeleton) lies on the FRC carina; no rotation. Corner alignment depends on where each scan was cropped. The upper end of the trachea is not used because it
  is only the edge of the scan.
- **Compared**: carina-aligned, rigid airway ICP, and the B-spline baseline with thoracic or lung mask, each with and without affine.
- Results go to `results/review_part1/` (`per_case.csv`, `summary.csv`, `paired_vs_baseline.csv`, `carina_check.png`, transforms).

Part 1 result (mean TRE in mm; case_055 left out because its FRC scan is cropped):

| Method | 21 cases | Without copd2, copd4, copd5 |
|---|---|---|
| No registration (carina aligned) | 14.45 | 13.80 |
| Rigid airway ICP | 13.05 | 12.12 |
| Baseline (thoracic) | 2.31 | 2.25 |
| Baseline (lung) | 3.73 | 2.13 |
| Baseline (lung) + affine | 3.47 | 2.02 |
| Baseline (thoracic) + affine | 2.22 | 2.15 |

The lung mask on both scans is accurate but fails in copd2 and copd5 (copd4 only without affine). In copd2 and copd5 the airway ICP leaves a
rotation error of 15° and 10° against the landmarks. `15` tests the lung mask on TLC only.

`16` is the control experiment on 19 cases (without copd2, copd5 and case_055): thoracic or lung mask, 16 or 8 mm B-spline grid, with and
without the corrField keypoints from `07`, all from the rigid + affine transform of part 1 with the same mask, next to corrField itself.
Results go to `results/review_controls/` (`summary.csv`, `per_case.csv`, `effects.csv` with one setting changed at a time, transforms).

Result (mean TRE in mm; P95 is the mean over cases; no registration failed):

| Method | 19 cases | DIR-Lab (8) | Lung250M-4B (11) | P95 | Worst case |
|---|---|---|---|---|---|
| No registration (carina aligned) | 14.27 | 15.96 | 13.03 | 28.15 | 22.71 |
| Rigid airway ICP | 12.36 | 14.59 | 10.73 | 25.31 | 21.79 |
| Baseline (thoracic) | 2.23 | 2.16 | 2.29 | 6.61 | 3.13 |
| Baseline (lung) | 2.27 | 2.32 | 2.24 | 7.03 | 4.97 |
| Baseline (thoracic) + affine | 2.14 | 1.91 | 2.30 | 6.06 | 3.13 |
| Baseline (lung) + affine | 2.02 | 1.69 | 2.25 | 5.42 | 3.00 |
| Baseline (thoracic) + affine, 8 mm | 2.31 | 2.07 | 2.49 | 6.95 | 3.49 |
| Baseline (lung) + affine, 8 mm | 2.18 | 2.02 | 2.29 | 6.61 | 3.74 |
| **corrField** | **1.65** | **1.05** | **2.08** | **3.72** | **2.77** |
| kp16_thor | 1.73 | 1.20 | 2.11 | 3.98 | 2.86 |
| kp16_lung | 1.73 | 1.20 | 2.12 | 4.01 | 2.89 |
| **kp8_thor** | **1.65** | **1.07** | **2.08** | **3.74** | **2.77** |
| **kp8_lung** | **1.66** | **1.06** | **2.10** | **3.83** | **2.80** |

Effect of one change at a time (mean change in mm, negative = better):

| Change | Without keypoints | With keypoints |
|---|---|---|
| Add keypoints | | −0.28 to −0.66 (better in 16–17 of 19 cases) |
| Grid 16 to 8 mm | +0.18 (thoracic), +0.16 (lung) | −0.08, −0.07 |
| Mask thoracic to lung | −0.12 (16 mm), −0.14 (8 mm) | below 0.01 |

- The keypoints give the largest gain. An 8 mm grid helps only together with them.
- The mask matters only without keypoints.
- Folding (`folded_pct`) of the 8 mm keypoint runs reaches 0.5–1.2 % of the lung in case_054 and case_056, whose FRC scans are cropped, and at most
  0.23 % elsewhere. It was not measured for corrField.
- copd2, copd5 and case_055 are not part of these means. `17` runs kp8_thor on copd2 and copd5 with the same settings.

<details><summary>Per-case mean TRE (all baselines with affine)</summary>

| Case | Thoracic 16 mm | Lung 16 mm | Thoracic 8 mm | Lung 8 mm | corrField | kp16_thor | kp16_lung | kp8_thor | kp8_lung |
|---|---|---|---|---|---|---|---|---|---|
| copd1 | 1.67 | 1.37 | 1.87 | 1.69 | 1.11 | 1.21 | 1.19 | 1.13 | 1.11 |
| copd10 | 2.11 | 1.58 | 3.37 | 1.96 | 1.09 | 1.24 | 1.24 | 1.11 | 1.11 |
| copd3 | 1.36 | 1.30 | 1.47 | 1.30 | 1.09 | 1.20 | 1.20 | 1.11 | 1.11 |
| copd4 | 1.89 | 1.86 | 1.81 | 3.74 | 1.07 | 1.28 | 1.25 | 1.09 | 1.09 |
| copd6 | 2.50 | 1.93 | 2.87 | 2.30 | 1.03 | 1.15 | 1.15 | 1.03 | 1.04 |
| copd7 | 1.45 | 1.39 | 1.35 | 1.20 | 1.07 | 1.21 | 1.20 | 1.08 | 1.08 |
| copd8 | 2.62 | 2.63 | 2.33 | 2.70 | 1.06 | 1.26 | 1.27 | 1.06 | 1.06 |
| copd9 | 1.71 | 1.49 | 1.51 | 1.26 | 0.91 | 1.07 | 1.07 | 0.92 | 0.91 |
| case_054 | 1.85 | 1.77 | 1.92 | 1.78 | 1.73 | 1.75 | 1.74 | 1.75 | 1.74 |
| case_056 | 2.24 | 2.28 | 2.32 | 2.33 | 2.31 | 2.25 | 2.26 | 2.33 | 2.34 |
| case_114 | 1.69 | 1.68 | 1.81 | 1.71 | 1.72 | 1.71 | 1.71 | 1.72 | 1.71 |
| case_115 | 2.16 | 2.14 | 2.43 | 2.01 | 1.92 | 2.04 | 2.02 | 1.91 | 1.91 |
| case_116 | 1.87 | 1.82 | 2.27 | 1.91 | 1.78 | 1.80 | 1.83 | 1.80 | 1.84 |
| case_119 | 2.75 | 2.52 | 3.12 | 2.76 | 2.18 | 2.15 | 2.19 | 2.15 | 2.18 |
| case_121 | 3.13 | 3.00 | 3.49 | 3.06 | 2.76 | 2.86 | 2.89 | 2.77 | 2.80 |
| case_122 | 2.27 | 2.13 | 2.33 | 2.17 | 1.46 | 1.51 | 1.49 | 1.51 | 1.49 |
| case_123 | 2.50 | 2.41 | 2.85 | 2.54 | 2.33 | 2.36 | 2.39 | 2.25 | 2.29 |
| case_094 | 2.03 | 2.10 | 2.13 | 2.16 | 1.96 | 2.00 | 2.00 | 1.96 | 1.98 |
| case_097 | 2.83 | 2.88 | 2.74 | 2.81 | 2.77 | 2.84 | 2.86 | 2.75 | 2.77 |

</details>

## Baseline results

Mean TRE in mm over the landmarks inside the TLC mask (all landmarks fell inside). Run of 2026-12-18,
all 25 cases in LPS orientation. Initial TRE of the DIR-Lab cases equals the published values.

| Dataset | Cases | Initial | Rigid | Final | Final P95 |
|---|---|---|---|---|---|
| DIR-Lab COPDGene | 10 | 23.36 | 15.60 | **2.34** | 8.36 |
| Lung250M-4B | 15 | 14.37 | 10.44 | **2.42** | 6.41 |
| All | 25 | 17.96 | 12.51 | **2.39** | 7.19 |

The baseline is at about **2.4 mm** mean TRE, against the 1 mm goal. Errors have long tails
(P95 up to 14 mm in copd2, copd8, copd9, case_055, case_097).

<details><summary>Per-case results</summary>

| Dataset | Case | Landmarks | Initial | Rigid | Final | Final P95 | Final max |
|---|---|---|---|---|---|---|---|
| DIR-Lab COPDGene | copd1 | 300 | 26.33 | 16.66 | **1.83** | 5.40 | 12.47 |
| DIR-Lab COPDGene | copd10 | 300 | 21.81 | 21.79 | **2.20** | 7.06 | 14.32 |
| DIR-Lab COPDGene | copd2 | 300 | 21.79 | 18.08 | **4.05** | 13.97 | 19.46 |
| DIR-Lab COPDGene | copd3 | 300 | 12.64 | 8.41 | **1.40** | 3.35 | 5.60 |
| DIR-Lab COPDGene | copd4 | 300 | 29.58 | 16.59 | **1.94** | 5.26 | 12.59 |
| DIR-Lab COPDGene | copd5 | 300 | 30.08 | 21.17 | **2.10** | 6.84 | 11.90 |
| DIR-Lab COPDGene | copd6 | 300 | 28.46 | 12.31 | **2.50** | 10.41 | 15.58 |
| DIR-Lab COPDGene | copd7 | 300 | 21.60 | 12.20 | **1.56** | 4.04 | 9.69 |
| DIR-Lab COPDGene | copd8 | 300 | 26.46 | 16.44 | **2.97** | 14.31 | 22.93 |
| DIR-Lab COPDGene | copd9 | 300 | 14.86 | 12.35 | **2.84** | 12.95 | 17.98 |
| Lung250M-4B | case_054 | 79 | 12.71 | 11.99 | **1.82** | 3.81 | 5.60 |
| Lung250M-4B | case_055 | 99 | 19.57 | 19.24 | **3.86** | 13.30 | 38.93 |
| Lung250M-4B | case_056 | 99 | 25.96 | 15.23 | **2.33** | 4.54 | 7.84 |
| Lung250M-4B | case_094 | 100 | 21.53 | 14.68 | **2.15** | 4.76 | 45.98 |
| Lung250M-4B | case_097 | 100 | 15.82 | 18.35 | **2.95** | 13.98 | 19.82 |
| Lung250M-4B | case_114 | 100 | 7.63 | 5.09 | **1.68** | 4.68 | 6.07 |
| Lung250M-4B | case_115 | 100 | 10.93 | 5.77 | **2.15** | 3.83 | 6.60 |
| Lung250M-4B | case_116 | 99 | 14.21 | 11.08 | **1.99** | 4.84 | 9.45 |
| Lung250M-4B | case_117 | 100 | 11.03 | 6.56 | **2.48** | 8.42 | 10.67 |
| Lung250M-4B | case_118 | 100 | 11.18 | 8.73 | **2.85** | 5.19 | 6.74 |
| Lung250M-4B | case_119 | 100 | 22.33 | 10.13 | **2.62** | 6.75 | 13.84 |
| Lung250M-4B | case_120 | 100 | 8.85 | 5.91 | **1.96** | 5.49 | 11.48 |
| Lung250M-4B | case_121 | 100 | 11.80 | 9.84 | **3.13** | 7.62 | 17.75 |
| Lung250M-4B | case_122 | 100 | 12.03 | 8.80 | **1.75** | 4.77 | 8.33 |
| Lung250M-4B | case_123 | 100 | 9.92 | 5.26 | **2.56** | 4.20 | 7.16 |

</details>
