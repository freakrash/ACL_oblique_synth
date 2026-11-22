"""
Stage: CROP / MASK — fixed-size ACL-centered ROI.

All views share the isotropic grid, so one index-space box crops all four. The box
is centered on the ACL foreground centroid (CROP_CENTER_ON="ACL") so the ligament
sits in the middle of the ROI. A foreground/tissue mask of the ACL target is saved
alongside (for a mask-weighted loss and region-restricted metrics).
"""
import json
import numpy as np, pandas as pd, SimpleITK as sitk
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C
from aclprep.s2_inventory import list_patients


def _centroid(a):
    m = np.abs(a) > 1e-4
    return np.argwhere(m).mean(0) if m.any() else np.array([s / 2 for s in a.shape])


def _crop_pad(a, center, size_zyx):
    out = np.zeros(size_zyx, dtype=a.dtype)
    start = [int(round(c - s / 2)) for c, s in zip(center, size_zyx)]
    src = [slice(max(0, st), min(a.shape[d], st + size_zyx[d])) for d, st in enumerate(start)]
    dst = [slice(s.start - st, s.start - st + (s.stop - s.start)) for s, st in zip(src, start)]
    out[tuple(dst)] = a[tuple(src)]
    return out


def process_patient(pid):
    src, dst = C.DIR_NORM / pid, C.DIR_CROP / pid
    dst.mkdir(parents=True, exist_ok=True)
    imgs = {v: sitk.ReadImage(str(src / f"{v}.nii.gz"), sitk.sitkFloat32) for v in C.REQUIRED_VIEWS}
    arrs = {v: sitk.GetArrayFromImage(im) for v, im in imgs.items()}
    center = _centroid(arrs[C.CROP_CENTER_ON] if C.CROP_CENTER_ON in arrs
                       else sum(arrs[v] for v in C.INPUT_VIEWS))
    size_zyx = tuple(reversed(C.CROP_SIZE_VOX))
    ref = imgs[C.REFERENCE_VIEW]
    start_xyz = [int(round(center[2 - d] - size_zyx[2 - d] / 2)) for d in range(3)]
    new_origin = ref.TransformIndexToPhysicalPoint([int(x) for x in start_xyz])
    for v in C.REQUIRED_VIEWS:
        c = _crop_pad(arrs[v], center, size_zyx)
        out = sitk.GetImageFromArray(c)
        out.SetSpacing(imgs[v].GetSpacing()); out.SetDirection(imgs[v].GetDirection()); out.SetOrigin(new_origin)
        sitk.WriteImage(out, str(dst / f"{v}.nii.gz"))
    # ACL foreground/tissue mask
    acl = _crop_pad(arrs[C.TARGET_VIEW], center, size_zyx)
    lo, hi = acl.min(), acl.max()
    mask = (acl > lo + C.FG_MASK_THRESHOLD * (hi - lo)).astype(np.float32)
    m = sitk.GetImageFromArray(mask); m.SetSpacing(imgs[C.TARGET_VIEW].GetSpacing())
    m.SetDirection(imgs[C.TARGET_VIEW].GetDirection()); m.SetOrigin(new_origin)
    sitk.WriteImage(m, str(dst / "ACL_mask.nii.gz"))


def run(ok_patients):
    C.ensure_dirs()
    for pid in ok_patients:
        process_patient(pid); print(f"   crop {pid} -> {C.CROP_SIZE_VOX}")
    return ok_patients


if __name__ == "__main__":
    m = pd.read_csv(C.MANIFEST_CSV, dtype={"patient_id": str})
    run(list_patients(m)); print("->", C.DIR_CROP)
