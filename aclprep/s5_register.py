"""
Stage: REGISTER / RESAMPLE  (SAG reference; header-init masked ACL refinement).

Per patient:
  - reference = SAG (whole-knee sagittal), N4-corrected.
  - COR, AX  -> SAG: rigid (6 DOF), multi-start, drift-gated.        [inputs: no leakage]
  - ACL      -> placed by DICOM HEADER geometry (identity in the shared scanner
               frame), then optionally refined with a MASKED rigid/similarity fit
               (6-7 DOF, metric within the ACL extent only), drift-gated against the
               header init. Full affine is deliberately NOT used. Deformable
               (coarse, regularized B-spline) is opt-in via TARGET_DEFORMABLE.
  - all four resampled onto ONE isotropic grid from the SAG FOV.

Through-plane detail at ISO_SPACING_MM is INTERPOLATED (2D thick source), not real.
"""
import json
import numpy as np, pandas as pd, SimpleITK as sitk
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C
from aclprep.s2_inventory import list_patients


def make_isotropic_grid(ref, spacing=C.ISO_SPACING_MM):
    spacing = [float(s) for s in spacing]
    R = np.array(ref.GetDirection(), float).reshape(3, 3)
    extent = np.array(ref.GetSpacing()) * np.array(ref.GetSize())
    size = np.maximum(1, np.round(extent / np.array(spacing))).astype(int)
    g = sitk.Image([int(x) for x in size], sitk.sitkFloat32)
    g.SetSpacing(spacing); g.SetDirection(ref.GetDirection())
    c = np.array(ref.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in ref.GetSize()]))
    g.SetOrigin([float(x) for x in (c - R @ (0.5 * (size - 1) * np.array(spacing)))])
    return g


def _fov_center(img):
    return np.array(img.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in img.GetSize()]))


def _drift_mm(fixed, t):
    c = _fov_center(fixed)
    return float(np.linalg.norm(np.array(t.TransformPoint(c.tolist())) - c))


def _mi_method(sampling=0.5):
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    r.SetMetricSamplingStrategy(r.REGULAR); r.SetMetricSamplingPercentage(sampling)
    r.SetInterpolator(sitk.sitkLinear)
    return r


def _rigid_once(fixed, moving, init):
    r = _mi_method()
    r.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200, 0.5)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4, 2, 1]); r.SetSmoothingSigmasPerLevel([2, 1, 0])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r.SetInitialTransform(init, inPlace=False)
    t = r.Execute(fixed, moving); return t, float(r.GetMetricValue())


def register_rigid_robust(fixed, moving):
    """COR/AX -> SAG. Multi-start rigid, drift-gated; never worse than scanner coords."""
    fixed = sitk.Cast(fixed, sitk.sitkFloat32); moving = sitk.Cast(moving, sitk.sitkFloat32)
    ident = sitk.Euler3DTransform()
    try:
        r0 = _mi_method(); r0.SetInitialTransform(ident, inPlace=False)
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
        try: t, mi = _rigid_once(fixed, moving, s)
        except Exception: continue
        d = _drift_mm(fixed, t)
        if d <= C.MAX_REG_DRIFT_MM: cands.append((t, mi, d))
    return min(cands, key=lambda c: c[1])


def register_target(fixed, moving):
    """
    ACL placement. INIT = DICOM header geometry (identity in the shared scanner
    frame — same-session series are already co-registered by FrameOfReference; we
    never center a low-content subvolume). Optional MASKED refinement within the
    ACL extent, drift-gated against the header init.
    Returns (transform, mi, drift_from_header, extra).
    """
    mode = C.TARGET_REGISTRATION
    header = sitk.Euler3DTransform()                       # identity = header placement
    if mode == "header":
        return header, 0.0, 0.0, {"mode": "header"}

    fixed = sitk.Cast(fixed, sitk.sitkFloat32); moving = sitk.Cast(moving, sitk.sitkFloat32)
    moving_mask = sitk.Cast(sitk.OtsuThreshold(moving, 0, 1, 200), sitk.sitkUInt8)   # ACL extent

    tf = sitk.Similarity3DTransform() if mode == "similarity" else sitk.Euler3DTransform()  # 7 or 6 DOF
    r = _mi_method(0.5)
    r.SetMetricMovingMask(moving_mask)                     # similarity only within ACL content
    r.SetOptimizerAsRegularStepGradientDescent(0.5, 1e-4, 200, 0.5)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4, 2, 1]); r.SetSmoothingSigmasPerLevel([2, 1, 0])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r.SetInitialTransform(tf, inPlace=False)               # starts from header (identity), NOT centered
    try:
        t = r.Execute(fixed, moving); mi = float(r.GetMetricValue())
    except Exception as e:
        return header, 0.0, 0.0, {"mode": "header(refine-failed)", "err": str(e)[:60]}

    drift = _drift_mm(fixed, t)
    if drift > C.TARGET_DRIFT_MM:                          # drift-gate against header init
        return header, 0.0, drift, {"mode": "header(drift-gated)", "refine_drift": round(drift, 1)}
    extra = {"mode": mode, "refine_drift": round(drift, 1)}

    if not C.TARGET_DEFORMABLE:
        return t, mi, drift, extra

    # opt-in: coarse, regularized B-spline on top of the masked rigid/similarity fit
    bspline = sitk.BSplineTransformInitializer(fixed, [int(x) for x in C.BSPLINE_MESH_SIZE])
    rb = _mi_method(0.3); rb.SetMetricMovingMask(moving_mask)
    rb.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=40)
    rb.SetShrinkFactorsPerLevel([2, 1]); rb.SetSmoothingSigmasPerLevel([1, 0]); rb.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    rb.SetMovingInitialTransform(t); rb.SetInitialTransform(bspline, inPlace=True)
    try:
        rb.Execute(fixed, moving); mi = float(rb.GetMetricValue())
    except Exception as e:
        return t, mi, drift, {**extra, "bspline": "failed", "err": str(e)[:60]}
    coeffs = [sitk.GetArrayFromImage(im) for im in bspline.GetCoefficientImages()]
    max_disp = float(np.sqrt(sum(c ** 2 for c in coeffs)).max())
    comp = sitk.CompositeTransform(3); comp.AddTransform(t); comp.AddTransform(bspline)
    return comp, mi, drift, {**extra, "mode": mode + "+bspline",
                             "max_disp_mm": round(max_disp, 1), "warp_flag": max_disp > C.BSPLINE_MAX_DISP_MM}


def process_patient(pid):
    src, dst = C.DIR_N4 / pid, C.DIR_REG / pid
    dst.mkdir(parents=True, exist_ok=True)
    ref = sitk.ReadImage(str(src / f"{C.REFERENCE_VIEW}.nii.gz"), sitk.sitkFloat32)
    grid = make_isotropic_grid(ref)
    log = {"reference": C.REFERENCE_VIEW, "grid_size": list(grid.GetSize()),
           "grid_spacing": list(grid.GetSpacing()), "target_reg": C.TARGET_REGISTRATION,
           "target_deformable": C.TARGET_DEFORMABLE, "views": {}}
    for view in (*C.INPUT_VIEWS, C.TARGET_VIEW):
        img = sitk.ReadImage(str(src / f"{view}.nii.gz"), sitk.sitkFloat32)
        if view == C.REFERENCE_VIEW:
            t, mi, drift, extra = sitk.Transform(3, sitk.sitkIdentity), 0.0, 0.0, {}
        elif view == C.TARGET_VIEW:
            t, mi, drift, extra = register_target(ref, img)
        else:
            t, mi, drift = register_rigid_robust(ref, img); extra = {}
        sitk.WriteImage(sitk.Resample(img, grid, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32),
                        str(dst / f"{view}.nii.gz"))
        try:
            sitk.WriteTransform(t, str(dst / f"{view}_to_ref.tfm"))
        except Exception:
            pass
        warn = f"drift {drift:.0f}mm" if drift > C.DRIFT_WARN_MM else (
            "warp %smm" % extra.get("max_disp_mm") if extra.get("warp_flag") else None)
        log["views"][view] = dict(mi=round(mi, 4), drift_mm=round(drift, 1), warn=warn, **extra)
    json.dump(log, open(dst / "register_log.json", "w"), indent=2)
    return log


def run(ok_patients):
    C.ensure_dirs()
    for pid in ok_patients:
        log = process_patient(pid)
        acl = log["views"]["ACL"]
        flags = [f"{v}:{d['warn']}" for v, d in log["views"].items() if d.get("warn")]
        print(f"   reg {pid}  ACL[{acl.get('mode')}] refine_drift={acl.get('refine_drift','-')}mm  " +
              " ".join(f"{v}={d['mi']}" for v, d in log["views"].items() if v in C.INPUT_VIEWS) +
              (("  !! " + " ".join(flags)) if flags else ""))
    return ok_patients


if __name__ == "__main__":
    m = pd.read_csv(C.MANIFEST_CSV, dtype={"patient_id": str})
    run(list_patients(m)); print("->", C.DIR_REG)
