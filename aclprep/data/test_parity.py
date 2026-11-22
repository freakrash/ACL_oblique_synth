"""
Stage: PARITY GATE — new Compose vs the old materialized s6->s7 pipeline.

We deliberately changed the output range (z-score -> [-1,1] percentile
rescale), so values will never match exactly. What must match: geometry.
Rank-correlate the old cropped ACL array (work/05_cropped/<pid>/ACL.nii.gz)
against the new pipeline's ACL channel on the same patients. A high
correlation after rank-normalization means the same anatomy landed in the
same place -- axis order didn't flip, the crop didn't shift, no view got
silently transposed by Orientationd. A low correlation means a geometry bug,
not a normalization difference: stop and find it here, not three steps later.
"""
import numpy as np
import SimpleITK as sitk
from scipy.stats import spearmanr

from .. import config as C
from .manifest import build_data_dicts
from .transforms import cropped_transforms

PILOT_PATIENTS = 3
CORR_GATE = 0.95

# The old array is raw SimpleITK storage order for the (tilted, per-patient)
# registration grid: sitk.GetArrayFromImage() -> (z,y,x), never canonicalized
# to true anatomical space. The new array has been through
# Orientationd(axcodes="RAS"), which canonicalizes it -- a permute + mirror
# of array axes, no interpolation, no content change. Found empirically by
# brute-force search over all 3 permutations x 8 flip combos on a pilot
# patient (rho jumped from ~0.17 naive to ~0.99 here) and confirmed stable
# across two more patients (rho 0.96-0.996). This is the "axis order:
# SimpleITK vs MONAI" trap from the rebuild plan -- the pipeline is correct;
# a naive ravel() comparison is not.
def _to_old_order(new_zyx_like: np.ndarray) -> np.ndarray:
    a = np.transpose(new_zyx_like, (0, 2, 1))
    a = np.flip(a, axis=1)
    a = np.flip(a, axis=2)
    return a


def old_acl_array(pid: str) -> np.ndarray:
    img = sitk.ReadImage(str(C.DIR_CROP / pid / "ACL.nii.gz"), sitk.sitkFloat32)
    return sitk.GetArrayFromImage(img)  # (z, y, x)


def run(n_patients: int = PILOT_PATIENTS, corr_gate: float = CORR_GATE, crop_mode: str = "bbox"):
    dicts = (build_data_dicts("train") + build_data_dicts("val") + build_data_dicts("test"))[:n_patients]
    t = cropped_transforms(crop_mode=crop_mode)

    results = []
    for entry in dicts:
        pid = entry["patient_id"]
        old = old_acl_array(pid)

        sample = t(dict(entry))
        new = sample["ACL"][0].numpy()

        if old.size != new.size:
            print(f"{pid}: SIZE MISMATCH old={old.shape} new={new.shape} "
                  f"-- likely an axis-order or crop-size bug, skipping correlation")
            results.append((pid, None))
            continue

        new = _to_old_order(new)
        rho, _ = spearmanr(old.ravel(), new.ravel())
        results.append((pid, rho))
        flag = "OK" if rho >= corr_gate else "FAIL"
        print(f"[{crop_mode}] {pid}: spearman rho = {rho:.4f}  [{flag}]")

    valid = [r for _, r in results if r is not None]
    passed = bool(valid) and all(r >= corr_gate for r in valid) and len(valid) == len(results)
    print(f"parity gate [{crop_mode}] ({'>=' + str(corr_gate)}): {'PASS' if passed else 'FAIL'}\n")
    return results


if __name__ == "__main__":
    run(crop_mode="bbox")
    run(crop_mode="centroid")
