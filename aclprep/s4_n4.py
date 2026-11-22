"""Stage: N4 bias-field correction (per view, before any intensity-based step)."""
import pandas as pd, SimpleITK as sitk
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C
from aclprep.s2_inventory import list_patients


def n4_correct(img, shrink=4, iters=(50, 50, 50, 50)):
    img = sitk.Cast(img, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    corr = sitk.N4BiasFieldCorrectionImageFilter(); corr.SetMaximumNumberOfIterations(list(iters))
    corr.Execute(sitk.Shrink(img, [shrink] * 3), sitk.Shrink(mask, [shrink] * 3))
    return img / sitk.Exp(corr.GetLogBiasFieldAsImage(img))


def run(ok_patients):
    C.ensure_dirs()
    for pid in ok_patients:
        src, dst = C.DIR_NIFTI / pid, C.DIR_N4 / pid
        dst.mkdir(parents=True, exist_ok=True)
        for v in C.REQUIRED_VIEWS:
            img = sitk.ReadImage(str(src / f"{v}.nii.gz"), sitk.sitkFloat32)
            sitk.WriteImage(n4_correct(img), str(dst / f"{v}.nii.gz"))
        print(f"   N4 {pid}")
    return ok_patients


if __name__ == "__main__":
    m = pd.read_csv(C.MANIFEST_CSV, dtype={"patient_id": str})
    run(list_patients(m)); print("->", C.DIR_N4)
