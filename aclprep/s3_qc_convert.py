"""Stage: DICOM QC + NIfTI CONVERSION. Load 4 selected series/patient, QC, write NIfTI."""
import re
import pandas as pd, pydicom, SimpleITK as sitk
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C
from aclprep.s2_inventory import selected_files, list_patients


def load_series(files):
    r = sitk.ImageSeriesReader(); r.SetFileNames([str(f) for f in files])
    return sitk.Cast(r.Execute(), sitk.sitkFloat32)


def detect_laterality(manifest_df, pid):
    row = manifest_df[(manifest_df.patient_id == pid) & manifest_df.selected].iloc[0]
    ds = pydicom.dcmread(row.file_path, stop_before_pixels=True)
    for t in ("Laterality", "ImageLaterality"):
        v = str(getattr(ds, t, "") or "").strip().upper()
        if v in ("L", "R"): return v
    for t in ("ProtocolName", "StudyDescription", "RequestedProcedureDescription", "SeriesDescription"):
        txt = str(getattr(ds, t, "") or "").upper()
        if re.search(r"\bRT\b|\bRIGHT\b", txt): return "R"
        if re.search(r"\bLT\b|\bLEFT\b", txt):  return "L"
    return None


def run(manifest_df):
    C.ensure_dirs()
    qc_rows, ok = [], []
    for pid in list_patients(manifest_df):
        issues, vols = [], {}
        present = [v for v in C.REQUIRED_VIEWS if selected_files(manifest_df, pid, v)]
        missing = set(C.REQUIRED_VIEWS) - set(present)
        if missing:
            qc_rows.append(dict(patient_id=pid, severity="ERROR", issue=f"missing {sorted(missing)}"))
            print(f"   {pid}: FAILED (missing {sorted(missing)})"); continue
        for v in C.REQUIRED_VIEWS:
            files = selected_files(manifest_df, pid, v)
            if len(files) < C.MIN_SLICES:
                qc_rows.append(dict(patient_id=pid, severity="WARN", issue=f"{v}: {len(files)} slices"))
            try: vols[v] = load_series(files)
            except Exception as e:
                qc_rows.append(dict(patient_id=pid, severity="ERROR", issue=f"{v}: unreadable {e}"))
        if any(r["severity"] == "ERROR" and r["patient_id"] == pid for r in qc_rows if r["patient_id"] == pid and "unreadable" in r["issue"]):
            continue
        acl = vols["ACL"]; cov = acl.GetSize()[2] * acl.GetSpacing()[2]
        lo, hi = C.ACL_COVERAGE_MM_RANGE
        if not (lo <= cov <= hi):
            qc_rows.append(dict(patient_id=pid, severity="WARN", issue=f"ACL coverage {cov:.0f}mm"))
        if detect_laterality(manifest_df, pid) is None:
            qc_rows.append(dict(patient_id=pid, severity="WARN", issue="laterality undetermined"))
        pdir = C.DIR_NIFTI / pid; pdir.mkdir(parents=True, exist_ok=True)
        for v, img in vols.items():
            sitk.WriteImage(img, str(pdir / f"{v}.nii.gz"))
        ok.append(pid)
    qc_df = pd.DataFrame(qc_rows, columns=["patient_id", "severity", "issue"])
    qc_df.to_csv(C.PATIENT_QC_CSV, index=False)
    return qc_df, ok


if __name__ == "__main__":
    m = pd.read_csv(C.MANIFEST_CSV, dtype={"patient_id": str})
    qc, ok = run(m); print(f"{len(ok)} passed ->", C.DIR_NIFTI)
    if not qc.empty: print(qc.to_string(index=False))
