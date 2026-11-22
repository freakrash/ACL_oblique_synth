"""
ACL footprint centroid error.

The ACL attaches at two footprints — femoral and tibial insertions. Their
centroids are a clinically meaningful way to score localization: for registration
QC (how far did the footprints move under refinement?) and, later, for synthesis
(how far is the SYNTHESIZED ACL footprint from the REAL one?).

TRUE footprints require the insertion sites to be localized. This module supports
two sources:
  1. LANDMARKS  — real femoral/tibial insertion points you provide (e.g. clicked in
                  3D Slicer), CSV at work/00_qc/footprints.csv with columns:
                  patient_id, fem_x, fem_y, fem_z, tib_x, tib_y, tib_z   (physical mm, LPS).
                  This gives the true footprint centroid error.
  2. PROXY      — no landmarks: estimate the two footprint regions by splitting the
                  ACL foreground along its principal (long) axis; superior half ->
                  femoral, inferior half -> tibial. Approximate — reported as PROXY.

`centroid_error(a, b)` is source-agnostic: the same call scores header-vs-refined
(registration QC now) and real-vs-synth (evaluation later).

Run:  python aclprep/footprint.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, pandas as pd, SimpleITK as sitk
from aclprep import config as C
from aclprep.s2_inventory import list_patients, build_manifest
from aclprep.s5_register import make_isotropic_grid

LANDMARKS_CSV = C.DIR_QC / "footprints.csv"
OUT_CSV = C.DIR_QC / "footprint_centroid_error.csv"


def _foreground(arr):
    lo, hi = np.percentile(arr[arr > arr.min()], [40, 99]) if np.any(arr > arr.min()) else (0, 1)
    return arr > lo


def footprint_centroids(img, seg=None):
    """Return {'femoral','tibial','ligament'} centroids in physical mm (LPS).
    seg: optional binary mask (numpy, z,y,x); else PROXY from ACL foreground."""
    a = sitk.GetArrayFromImage(img)
    mask = seg.astype(bool) if seg is not None else _foreground(a)
    idx = np.argwhere(mask)                                    # (N, 3) in z,y,x
    if len(idx) < 20:
        return None
    D = np.array(img.GetDirection(), float).reshape(3, 3)
    sp = np.array(img.GetSpacing()); org = np.array(img.GetOrigin())
    phys = org + (idx[:, ::-1] * sp) @ D.T                     # -> physical LPS (x,y,z)
    ctr = phys.mean(0)
    pc = np.linalg.svd(phys - ctr, full_matrices=False)[2][0]  # principal (long) axis
    proj = (phys - ctr) @ pc
    g1, g2 = phys[proj >= np.median(proj)], phys[proj < np.median(proj)]
    c1, c2 = g1.mean(0), g2.mean(0)
    fem, tib = (c1, c2) if c1[2] > c2[2] else (c2, c1)         # z = S-I; femur is superior
    return {"femoral": fem, "tibial": tib, "ligament": ctr}


def centroid_error(a, b):
    """Per-footprint Euclidean distance (mm) between two centroid dicts + mean."""
    e = {k: float(np.linalg.norm(np.asarray(a[k]) - np.asarray(b[k]))) for k in ("femoral", "tibial")}
    e["mean"] = float(np.mean([e["femoral"], e["tibial"]]))
    return e


def _load_landmarks():
    if not LANDMARKS_CSV.exists():
        return {}
    df = pd.read_csv(LANDMARKS_CSV, dtype={"patient_id": str})
    return {r.patient_id: {"femoral": np.array([r.fem_x, r.fem_y, r.fem_z]),
                            "tibial":  np.array([r.tib_x, r.tib_y, r.tib_z]),
                            "ligament": np.array([(r.fem_x + r.tib_x) / 2, (r.fem_y + r.tib_y) / 2,
                                                  (r.fem_z + r.tib_z) / 2])}
            for _, r in df.iterrows()}


def run():
    ex = pd.read_csv(C.EXPLORE_CSV, dtype={"patient_id": str})
    ok = list_patients(build_manifest(ex))
    landmarks = _load_landmarks()
    src_kind = "LANDMARKS (true)" if landmarks else "PROXY (PCA long-axis split — approximate)"
    print(f"footprint source: {src_kind}\n")
    print(f"{'pid':10} {'femoral_shift':>14} {'tibial_shift':>13} {'mean_mm':>9}")
    rows = []
    for pid in ok:
        n4 = C.DIR_N4 / pid
        sag = sitk.ReadImage(str(n4 / "SAG.nii.gz"), sitk.sitkFloat32)
        acl = sitk.ReadImage(str(n4 / "ACL.nii.gz"), sitk.sitkFloat32)
        grid = make_isotropic_grid(sag)
        header  = sitk.Resample(acl, grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        refined = sitk.ReadImage(str(C.DIR_REG / pid / "ACL.nii.gz"), sitk.sitkFloat32)  # placed by pipeline
        c_head, c_ref = footprint_centroids(header), footprint_centroids(refined)
        if c_head is None or c_ref is None:
            print(f"{pid:10}  (insufficient ACL foreground)"); continue
        err = centroid_error(c_head, c_ref)                    # footprint shift: header -> refined
        row = dict(patient_id=pid, source=("landmark" if landmarks else "proxy"),
                   femoral_shift_mm=round(err["femoral"], 2), tibial_shift_mm=round(err["tibial"], 2),
                   mean_shift_mm=round(err["mean"], 2))
        if pid in landmarks:                                   # true error vs your landmarks (in refined frame)
            row["true_vs_landmark_mm"] = round(centroid_error(c_ref, landmarks[pid])["mean"], 2)
        rows.append(row)
        print(f"{pid:10} {err['femoral']:14.2f} {err['tibial']:13.2f} {err['mean']:9.2f}")
    df = pd.DataFrame(rows); df.to_csv(OUT_CSV, index=False)
    if len(df):
        print(f"\nmean footprint centroid shift (header->refined): "
              f"femoral {df.femoral_shift_mm.mean():.2f} mm | tibial {df.tibial_shift_mm.mean():.2f} mm | "
              f"overall {df.mean_shift_mm.mean():.2f} mm")
    print("->", OUT_CSV)
    return df


if __name__ == "__main__":
    run()
