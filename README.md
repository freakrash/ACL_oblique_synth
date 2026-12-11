# ACL Oblique-Sagittal MRI Synthesis — Preprocessing

Preprocess multi-plane knee MRI (SAG/COR/AX, fat-sat PD) into voxel-aligned
tensor pairs for a **paired pix2pix-style 3D PatchGAN** that synthesizes the
oblique-sagittal **ACL** sequence.

> **Scope:** this repository is the **data preprocessing and registration** stage
> only. Model training (the PatchGAN) is not included here, and no patient data
> is in the repository.

## Pipeline
```
explore -> group-by-exam -> dedup/order -> metadata filter -> classify/select
-> DICOM QC -> NIfTI -> N4 -> register/resample -> normalize -> crop/mask
-> split (patient/scanner/date) -> dataset
```

## Registration design (the spec, as implemented)

- **Reference** = SAG (per-patient). COR & AX → SAG, **rigid (6 DOF)**,
  **multi-start**, **drift-gated** (`s5_register.register_rigid_robust`).
- **Common grid**: one isotropic lattice from the SAG FOV (`ISO_SPACING_MM`);
  through-plane detail is *interpolated*, not recovered.
- **ACL target** (`register_target`):
  - **init = DICOM header geometry** (identity in the shared scanner frame — same
    session; never centered-on-volume for a low-content subvolume),
  - **masked refinement** within the ACL extent only (Otsu mask on the ACL), as
    **rigid (6 DOF)** or **similarity (7 DOF)** — *not* full affine,
  - **drift-gated** against the header init (`TARGET_DRIFT_MM`): a refinement that
    wanders too far is rejected back to the header placement,
  - **deformable** = opt-in only (`TARGET_DEFORMABLE`): coarse, regularized B-spline.
- **ROI**: fixed ACL-centered crop, applied identically to SAG/COR/AX + ACL →
  voxel-wise correspondence.
- **Input** = SAG+COR+AX stacked channels; **target** = registered ACL patch;
  **training** = paired L1 + PatchGAN adversarial.

## Key config (`aclprep/config.py`)
`REFERENCE_VIEW`, `INPUT_REG_TYPE`, `ISO_SPACING_MM`, `TARGET_REGISTRATION`
(`header`|`rigid`|`similarity`), `TARGET_DRIFT_MM`, `TARGET_DEFORMABLE`,
`CROP_SIZE_VOX`, `CLIP_PERCENTILES`, `SPLIT_FRACTIONS`, `STRATIFY_BY`.

## Run
```bash
pip install -r requirements.txt
export ACL_DICOM_ROOT=/path/to/knee_dicom   # raw DICOM folder; outputs go to ./work
python run_preprocess.py            # all stages
python run_preprocess.py --from 5   # resume from a stage

from aclprep.s9_dataset import make_dataset_class
ACLDataset = make_dataset_class()
train = ACLDataset("train", patch_size=(64, 96, 96))
val   = ACLDataset("val")
```

## Tests

```bash
pip install pytest
pytest
```

`tests/test_isotropic_grid.py` checks on synthetic images that the shared isotropic grid keeps the reference volume's direction, physical centre and extent, including for an oblique acquisition. The tests need no patient data.

## Proposed 3-stage registration
`aclprep/registration.py` is a drop-in superset of `s5_register`: bone-weighted
rigid alignment of COR/AX to SAG, header-initialised masked ACL refinement, and
oblique reformats along the ACL long axis. Run it with `python -m aclprep.registration`.

## QC
`work/00_qc/` (inventory, patient QC, split, patient table) and
`work/03_registered/<pid>/register_log.json` — per-view MI, `refine_drift`
(ACL vs header), and any `warp_flag`. Eyeball a checkerboard for flagged cases.
