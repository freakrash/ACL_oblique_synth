"""Stage: INTENSITY NORMALIZATION — percentile clip + foreground z-score, identical per view."""
import numpy as np, pandas as pd, SimpleITK as sitk
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C
from aclprep.s2_inventory import list_patients


def clip_zscore(img):
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    fg = a[a > 0]
    if fg.size == 0: return a
    lo, hi = np.percentile(fg, C.CLIP_PERCENTILES); a = np.clip(a, lo, hi)
    m, s = a[a > 0].mean(), a[a > 0].std()
    return (a - m) / (s if s > 1e-6 else 1.0)


def run(ok_patients):
    C.ensure_dirs()
    for pid in ok_patients:
        src, dst = C.DIR_REG / pid, C.DIR_NORM / pid
        dst.mkdir(parents=True, exist_ok=True)
        for v in C.REQUIRED_VIEWS:
            img = sitk.ReadImage(str(src / f"{v}.nii.gz"), sitk.sitkFloat32)
            out = sitk.GetImageFromArray(clip_zscore(img)); out.CopyInformation(img)
            sitk.WriteImage(out, str(dst / f"{v}.nii.gz"))
        print(f"   norm {pid}")
    return ok_patients


if __name__ == "__main__":
    m = pd.read_csv(C.MANIFEST_CSV, dtype={"patient_id": str})
    run(list_patients(m)); print("->", C.DIR_NORM)
