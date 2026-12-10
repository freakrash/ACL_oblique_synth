"""Stage: EXPLORE — read every DICOM header into a flat table and characterize the raw set."""
import numpy as np, pandas as pd, pydicom
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C
def _tag(ds, k, d=""):
    v = getattr(ds, k, d); return str(v).strip() if v not in (None, "") else d
def _slice_pos(ds):
    try:
        p = [float(v) for v in ds.ImagePositionPatient]; i = [float(v) for v in ds.ImageOrientationPatient]
        return float(np.dot(p, np.cross(i[:3], i[3:])))
    except Exception:
        try: return float(ds.InstanceNumber)
        except Exception: return 0.0
def explore():
    assert C.DICOM_ROOT.is_dir(), f"DICOM folder not found: {C.DICOM_ROOT} (set ACL_DICOM_ROOT)"
    rows = []
    for fp in sorted(C.DICOM_ROOT.rglob(C.DICOM_GLOB)):
        if not fp.is_file(): continue
        try: ds = pydicom.dcmread(str(fp), stop_before_pixels=True)
        except Exception: continue
        px = getattr(ds, "PixelSpacing", [None, None])
        rows.append(dict(
            file_path=str(fp), sop_uid=_tag(ds, "SOPInstanceUID", str(fp)),
            patient_id=_tag(ds, "PatientID", "UNK"), study_uid=_tag(ds, "StudyInstanceUID"),
            series_uid=_tag(ds, "SeriesInstanceUID"), series_desc=_tag(ds, "SeriesDescription"),
            modality=_tag(ds, "Modality"), body_part=_tag(ds, "BodyPartExamined"),
            acq_type=_tag(ds, "MRAcquisitionType"), study_date=_tag(ds, "StudyDate"),
            manufacturer=_tag(ds, "Manufacturer"), model=_tag(ds, "ManufacturerModelName"),
            field_strength=_tag(ds, "MagneticFieldStrength"),
            laterality=_tag(ds, "Laterality") or _tag(ds, "ImageLaterality"),
            protocol=_tag(ds, "ProtocolName"), study_desc=_tag(ds, "StudyDescription"),
            rows=_tag(ds, "Rows"), cols=_tag(ds, "Columns"),
            px_spacing=float(px[0]) if px[0] else None,
            slice_thickness=float(getattr(ds, "SliceThickness", 0) or 0), slice_pos=_slice_pos(ds)))
    df = pd.DataFrame(rows)
    C.ensure_dirs(); df.to_csv(C.EXPLORE_CSV, index=False)
    return df

def summarize(df):
    print(f"files={len(df)}  patients={df.patient_id.nunique()}  exams={df.study_uid.nunique()}  series={df.series_uid.nunique()}")
    print(f"scanners: {sorted(set((df.model + ' ' + df.field_strength.astype(str) + 'T')))}")
    print(f"field strengths: {sorted(df.field_strength.unique())}  |  dates: {sorted(df.study_date.unique())}")
    epp = df.groupby('patient_id').study_uid.nunique()
    if (epp > 1).any(): print(f"⚠️ multi-exam patients: {epp[epp>1].to_dict()}")
if __name__ == "__main__":
    summarize(explore()); print("->", C.EXPLORE_CSV)

df = pd.read_csv(C.EXPLORE_CSV)
df.groupby('series_desc')[['px_spacing', 'slice_thickness']].describe()
df.head()


