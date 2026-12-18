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
src/
  ctbd_core.py                         # registration core (port of TLC2FRC_Mapper step 0)
tests/
  test_synthetic.py                    # synthetic end-to-end check with real elastix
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

## Status

- Initial TRE of all 10 DIR-Lab cases matches the values published by DIR-Lab (data loading verified).
- First full run: 20 of 25 cases registered normally (e.g. copd1 1.86 mm, copd9 1.53 mm, Lung250M 054 1.82 mm).
  copd3–copd7 failed in the rigid step because of a carina detection error, now fixed.
- A full re-run with the fixed code is in progress; the results table will be added here.
