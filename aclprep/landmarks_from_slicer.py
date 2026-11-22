"""
Convert 3D Slicer / ITK-SNAP footprint landmarks -> work/00_qc/footprints.csv
(the file footprint.py reads for the TRUE footprint centroid error).

Input: one file per patient in  work/00_qc/landmarks_raw/<patient_id>.fcsv (or .csv),
each holding 2 control points — the femoral and tibial ACL insertions — placed on
work/03_registered/<pid>/ACL.nii.gz. Points are matched by label containing
'fem'/'tib' (case-insensitive); if unlabeled, the FIRST point is taken as femoral
and the SECOND as tibial.

Coordinates: Slicer exports RAS; DICOM/SimpleITK use LPS, so x and y are negated
(x_lps=-R, y_lps=-A, z_lps=S). Output columns:
    patient_id, fem_x, fem_y, fem_z, tib_x, tib_y, tib_z   (physical mm, LPS)

Run:  python aclprep/landmarks_from_slicer.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import csv
import pandas as pd
from aclprep import config as C

RAW_DIR = C.DIR_QC / "landmarks_raw"


def _parse_points(path):
    """Return list of (label, R, A, S) from a Slicer .fcsv or a generic csv."""
    pts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            nums = []
            for p in parts:
                try: nums.append(float(p))
                except ValueError: nums.append(None)
            # first three consecutive floats = coordinates (fcsv: cols 1,2,3 are x,y,z=RAS)
            coord_idx = next((i for i in range(len(nums) - 2)
                              if nums[i] is not None and nums[i+1] is not None and nums[i+2] is not None), None)
            if coord_idx is None:
                continue
            R, A, S = nums[coord_idx], nums[coord_idx+1], nums[coord_idx+2]
            label = " ".join(p for p in parts if p and all(c not in p for c in "0123456789.")) or ""
            pts.append((label.lower(), R, A, S))
    return pts


def _pick(pts):
    fem = next((p for p in pts if "fem" in p[0]), None)
    tib = next((p for p in pts if "tib" in p[0]), None)
    if fem is None or tib is None:                 # fall back to order: 1st=femoral, 2nd=tibial
        if len(pts) >= 2:
            fem = fem or pts[0]; tib = tib or pts[1]
        else:
            return None
    return fem, tib


def _ras_to_lps(p):
    return (-p[1], -p[2], p[3])                    # (x,y,z)_LPS = (-R, -A, S)


def run():
    if not RAW_DIR.exists():
        print(f"create {RAW_DIR} and put one <patient_id>.fcsv per patient there"); return
    rows = []
    for f in sorted(list(RAW_DIR.glob("*.fcsv")) + list(RAW_DIR.glob("*.csv"))):
        pid = f.stem
        picked = _pick(_parse_points(f))
        if picked is None:
            print(f"  {pid}: could not find 2 points — skipped"); continue
        (fx, fy, fz), (tx, ty, tz) = _ras_to_lps(picked[0]), _ras_to_lps(picked[1])
        rows.append(dict(patient_id=pid, fem_x=fx, fem_y=fy, fem_z=fz, tib_x=tx, tib_y=ty, tib_z=tz))
        print(f"  {pid}: femoral {(fx,fy,fz)}  tibial {(tx,ty,tz)}")
    if not rows:
        print("no landmarks parsed"); return
    out = C.DIR_QC / "footprints.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {len(rows)} patients -> {out}\nnow run:  python aclprep/footprint.py")


if __name__ == "__main__":
    run()
