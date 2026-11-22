"""
registration.py — Proposed 3-stage ACL registration (drop-in for aclprep).

Runs AFTER N4 (reads DIR_N4) and writes DIR_REG in the SAME layout the downstream
normalize/crop/dataset stages already expect (SAG/COR/AX/ACL on one isotropic
grid), PLUS Stage-3 oblique reformats under <pid>/reformat/. So it slots straight
between s4_n4 and s6_normalize — it is a superset of s5_register.

  Stage 1  COR & AX -> SAG, rigid, multi-start, drift-gated, weighted to the bony
           joint (femoral condyles + tibial plateau) via a central-joint fixed mask
           rather than peripheral soft tissue.                       [HECKER2021]
  Stage 2  ACL placed by DICOM HEADER geometry, then a small MASKED rigid/similarity
           refinement inside the ACL box (tibial->femoral insertion extent),
           drift-gated against the header init.        [KOSTRUB2020/THÜRIG2024/LIN2023]
  Stage 3  reslice the fused isotropic volume into an ACL long-axis oblique plane and
           an ACL oblique-axial plane (MPR) for full-length / bundle visualization.
                                                       [ARAUJO2012/CHEN2024/OTSUBO2017]

Run:  python aclprep/registration.py      (or  python -m aclprep.registration)
"""
import json, os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, pandas as pd, SimpleITK as sitk
from aclprep import config as C
from aclprep.s2_inventory import list_patients
from aclprep.s5_register import make_isotropic_grid, _drift_mm, _mi_method, register_target

# ── config fallbacks (so this file is drop-in without editing config.py) ────
BONE_MASK_CENTRAL_FRAC = getattr(C, "BONE_MASK_CENTRAL_FRAC", 0.70)
REFORMAT_PLANES        = getattr(C, "REFORMAT_PLANES", True)
REFORMAT_SPACING_MM    = getattr(C, "REFORMAT_SPACING_MM", C.ISO_SPACING_MM)
REFORMAT_SIZE_VOX      = getattr(C, "REFORMAT_SIZE_VOX", C.CROP_SIZE_VOX)


# ── Stage 1: bone-weighted rigid COR/AX -> SAG ─────────────────────────────
def joint_bone_mask(ref, central_frac=BONE_MASK_CENTRAL_FRAC):
    """Foreground restricted to the central FOV, where the femoral condyles and
    tibial plateau sit — down-weights peripheral soft tissue/skin so the rigid fit
    is driven by the bony joint. NOTE: a true condyle/plateau weighting would use a
    bone segmentation; this central-joint mask is a fast, seg-free proxy."""
    fg = sitk.GetArrayFromImage(sitk.OtsuThreshold(ref, 0, 1, 200))
    Z, Y, X = fg.shape
    box = np.zeros_like(fg)
    def lohi(n): return int(n * (1 - central_frac) / 2), int(n * (1 + central_frac) / 2)
    (z0, z1), (y0, y1), (x0, x1) = lohi(Z), lohi(Y), lohi(X)
    box[z0:z1, y0:y1, x0:x1] = 1
    m = sitk.GetImageFromArray((fg * box).astype(np.uint8)); m.CopyInformation(ref)
    return m


def register_rigid_bone_weighted(fixed, moving, fixed_mask):
    """Multi-start rigid COR/AX->SAG with the metric restricted to the bony-joint
    mask; drift-gated; never worse than scanner coordinates (identity)."""
    fixed = sitk.Cast(fixed, sitk.sitkFloat32); moving = sitk.Cast(moving, sitk.sitkFloat32)

    def once(init):
        r = _mi_method(); r.SetMetricFixedMask(fixed_mask)
        r.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200, 0.5)
        r.SetOptimizerScalesFromPhysicalShift()
        r.SetShrinkFactorsPerLevel([4, 2, 1]); r.SetSmoothingSigmasPerLevel([2, 1, 0])
        r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        r.SetInitialTransform(init, inPlace=False)
        return r.Execute(fixed, moving), float(r.GetMetricValue())

    ident = sitk.Euler3DTransform()
    try:
        r0 = _mi_method(); r0.SetMetricFixedMask(fixed_mask); r0.SetInitialTransform(ident, inPlace=False)
        cands = [(ident, float(r0.MetricEvaluate(fixed, moving)), 0.0)]
    except Exception:
        cands = [(ident, 0.0, 0.0)]
    seeds = [sitk.Euler3DTransform()]
    for mode in (sitk.CenteredTransformInitializerFilter.GEOMETRY, sitk.CenteredTransformInitializerFilter.MOMENTS):
        base = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(), mode)
        for yaw in (0.0, np.pi):
            e = sitk.Euler3DTransform(); e.SetCenter(base.GetCenter()); e.SetTranslation(base.GetTranslation())
            e.SetRotation(0.0, 0.0, yaw); seeds.append(e)
    for s in seeds:
        try: t, mi = once(s)
        except Exception: continue
        d = _drift_mm(fixed, t)
        if d <= C.MAX_REG_DRIFT_MM: cands.append((t, mi, d))
    return min(cands, key=lambda c: c[1])


# ── Stage 3: MPR oblique reformats ──────────────────────────────────────────
def _make_grid_at(center, direction, size_xyz, spacing):
    D = np.array(direction, float).reshape(3, 3)
    half = np.array([0.5 * (s - 1) * sp for s, sp in zip(size_xyz, spacing)])
    g = sitk.Image([int(s) for s in size_xyz], sitk.sitkFloat32)
    g.SetSpacing([float(s) for s in spacing]); g.SetDirection([float(x) for x in direction])
    g.SetOrigin([float(x) for x in (np.array(center) - D @ half)])
    return g


def _acl_centroid_phys(acl_on_grid, grid):
    a = sitk.GetArrayFromImage(acl_on_grid)
    thr = a.min() + 0.15 * (a.max() - a.min())
    idx = np.argwhere(a > thr)
    c_zyx = idx.mean(0) if len(idx) else np.array([s / 2 for s in a.shape])
    return grid.TransformContinuousIndexToPhysicalPoint([float(c_zyx[2]), float(c_zyx[1]), float(c_zyx[0])])


def reformat_oblique(resampled, grid, acl_header_img, dst):
    """Reslice the fused isotropic channels into two ACL-aligned oblique frames:
    long-axis (the ACL's own acquisition orientation, spanning the ligament) and
    oblique-axial (perpendicular — ligament cross-sections)."""
    center = _acl_centroid_phys(resampled[C.TARGET_VIEW], grid)
    D = np.array(acl_header_img.GetDirection(), float).reshape(3, 3)
    long_dir = tuple(D.flatten())                       # ACL long-axis oblique = native ACL plane
    Dax = D.copy(); Dax[:, [1, 2]] = Dax[:, [2, 1]]     # swap through-plane <-> in-plane -> perpendicular
    axial_dir = tuple(Dax.flatten())
    out = {}
    for name, direction in (("long_axis", long_dir), ("oblique_axial", axial_dir)):
        rgrid = _make_grid_at(center, direction, REFORMAT_SIZE_VOX, REFORMAT_SPACING_MM)
        odir = dst / "reformat" / name; odir.mkdir(parents=True, exist_ok=True)
        for v, im in resampled.items():
            sitk.WriteImage(sitk.Resample(im, rgrid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32),
                            str(odir / f"{v}.nii.gz"))
        # a mean-of-inputs "fused" reformat, handy for QC of the reconstructed plane
        fused = sum(sitk.GetArrayFromImage(sitk.Resample(resampled[v], rgrid, sitk.Transform(), sitk.sitkLinear))
                    for v in C.INPUT_VIEWS) / len(C.INPUT_VIEWS)
        fim = sitk.GetImageFromArray(fused.astype(np.float32)); fim.CopyInformation(
            sitk.Resample(resampled[C.REFERENCE_VIEW], rgrid, sitk.Transform(), sitk.sitkLinear))
        sitk.WriteImage(fim, str(odir / "FUSED.nii.gz"))
        out[name] = list(rgrid.GetSize())
    return out


# ── per-patient orchestration ──────────────────────────────────────────────
def process_patient(pid):
    pid = str(pid)
    src, dst = C.DIR_N4 / pid, C.DIR_REG / pid
    dst.mkdir(parents=True, exist_ok=True)
    imgs = {v: sitk.ReadImage(str(src / f"{v}.nii.gz"), sitk.sitkFloat32) for v in C.REQUIRED_VIEWS}
    ref = imgs[C.REFERENCE_VIEW]
    grid = make_isotropic_grid(ref)
    bone = joint_bone_mask(ref)
    log = {"reference": C.REFERENCE_VIEW, "grid_size": list(grid.GetSize()),
           "grid_spacing": list(grid.GetSpacing()), "target_reg": C.TARGET_REGISTRATION, "views": {}}

    resampled = {}
    # Stage 1: reference + bone-weighted COR/AX
    resampled[C.REFERENCE_VIEW] = sitk.Resample(ref, grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    log["views"][C.REFERENCE_VIEW] = dict(stage=1, role="reference", mi=0.0, drift_mm=0.0)
    for v in C.INPUT_VIEWS:
        if v == C.REFERENCE_VIEW:
            continue
        t, mi, drift = register_rigid_bone_weighted(ref, imgs[v], bone)
        resampled[v] = sitk.Resample(imgs[v], grid, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        try: sitk.WriteTransform(t, str(dst / f"{v}_to_SAG.tfm"))
        except Exception: pass
        log["views"][v] = dict(stage=1, mi=round(mi, 4), drift_mm=round(drift, 1),
                               warn=(f"drift {drift:.0f}mm" if drift > C.DRIFT_WARN_MM else None))

    # Stage 2: ACL header-placed + masked refinement (reused, drift-gated)
    t_acl, mi, drift, extra = register_target(ref, imgs[C.TARGET_VIEW])
    resampled[C.TARGET_VIEW] = sitk.Resample(imgs[C.TARGET_VIEW], grid, t_acl, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    try: sitk.WriteTransform(t_acl, str(dst / "ACL_to_SAG.tfm"))
    except Exception: pass
    log["views"][C.TARGET_VIEW] = dict(stage=2, mi=round(mi, 4), refine_drift_mm=round(drift, 1), **extra)

    # write the iso-grid views the downstream stages consume
    for v, im in resampled.items():
        sitk.WriteImage(im, str(dst / f"{v}.nii.gz"))

    # Stage 3: oblique reformats
    if REFORMAT_PLANES:
        log["reformat"] = reformat_oblique(resampled, grid, imgs[C.TARGET_VIEW], dst)

    json.dump(log, open(dst / "register_log.json", "w"), indent=2)
    return log


def run(ok_patients):
    C.ensure_dirs()
    for pid in ok_patients:
        log = process_patient(pid)
        acl = log["views"][C.TARGET_VIEW]
        flags = [f"{v}:{d['warn']}" for v, d in log["views"].items() if d.get("warn")]
        print(f"   reg {pid}  ACL[{acl.get('mode')}] refine_drift={acl.get('refine_drift_mm','-')}mm  " +
              " ".join(f"{v}={log['views'][v].get('mi')}" for v in C.INPUT_VIEWS if v in log["views"]) +
              (f"  reformat={list(log.get('reformat', {}).keys())}" if REFORMAT_PLANES else "") +
              (("  !! " + " ".join(flags)) if flags else ""))
    return ok_patients


if __name__ == "__main__":
    m = pd.read_csv(C.MANIFEST_CSV, dtype={"patient_id": str})
    run(list_patients(m))
    print("->", C.DIR_REG)
