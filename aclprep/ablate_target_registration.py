"""
Ablation: justify the ACL target-registration mode by TARGET METRICS.

For every patient, fit the ACL target to SAG (N4) three ways and report the final
masked Mattes MI (computed only inside the ACL extent; lower = better):
    - rigid              (6 DOF)
    - similarity         (7 DOF: rigid + isotropic scale)
    - rigid + deformable (coarse B-spline on top of rigid)

Principle: keep rigid/similarity first; adopt deformable ONLY if it improves the
target metric for the RIGHT reason. The B-spline max displacement is printed so a
metric gain bought by an implausibly large warp (overfitting on the sparse, low-
content subvolume) can be spotted and rejected.

Run:  python aclprep/ablate_target_registration.py
  (or python -m aclprep.ablate_target_registration)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, pandas as pd, SimpleITK as sitk
from aclprep import config as C, s2_inventory
from aclprep import s5_register as R

# Compare raw fit quality of each mode -> disable the drift gate so no fit is
# replaced by the header fallback during the ablation.
C.TARGET_DRIFT_MM = 1e9

MODES = [("rigid", False), ("similarity", False), ("rigid", True)]  # rigid | similarity | rigid+deformable


def run():
    ex = pd.read_csv(C.EXPLORE_CSV, dtype={"patient_id": str})
    ok = s2_inventory.list_patients(s2_inventory.build_manifest(ex))

    rows = []
    print(f"{'pid':10} {'rigid':>9} {'similar':>9} {'rig+bspl':>9}   bspl_maxdisp(mm)")
    for pid in ok:
        src = C.DIR_N4 / str(pid)
        sag = sitk.ReadImage(str(src / "SAG.nii.gz"), sitk.sitkFloat32)
        acl = sitk.ReadImage(str(src / "ACL.nii.gz"), sitk.sitkFloat32)
        res = {}
        for mode, deform in MODES:
            C.TARGET_REGISTRATION, C.TARGET_DEFORMABLE = mode, deform
            try:
                _, mi, _, extra = R.register_target(sag, acl)
            except Exception as e:
                mi, extra = float("nan"), {"err": str(e)[:40]}
            res[(mode, deform)] = (mi, extra)
        r_mi = res[("rigid", False)][0]; s_mi = res[("similarity", False)][0]
        b_mi = res[("rigid", True)][0];  b_disp = res[("rigid", True)][1].get("max_disp_mm", "-")
        rows.append((pid, r_mi, s_mi, b_mi))
        print(f"{pid:10} {r_mi:9.4f} {s_mi:9.4f} {b_mi:9.4f}   {b_disp}")

    a = np.array([[r[1], r[2], r[3]] for r in rows], float)
    print("\nmean final masked MI (lower = better):")
    print(f"  rigid            {a[:, 0].mean():.4f}")
    print(f"  similarity       {a[:, 1].mean():.4f}")
    print(f"  rigid+deformable {a[:, 2].mean():.4f}")
    imp_b = a[:, 0] - a[:, 2]      # positive => deformable improved (more negative MI)
    imp_s = a[:, 0] - a[:, 1]
    print(f"\ndeformable vs rigid: improved in {int((imp_b > 1e-3).sum())}/{len(rows)} patients, "
          f"mean delta {imp_b.mean():+.4f} ({100 * imp_b.mean() / abs(a[:, 0].mean()):+.1f}%)")
    print(f"similarity vs rigid: improved in {int((imp_s > 1e-3).sum())}/{len(rows)} patients, "
          f"mean delta {imp_s.mean():+.4f}")
    return rows


if __name__ == "__main__":
    run()
