"""
Stage: GROUP-BY-EXAM -> DEDUP/ORDER -> METADATA FILTER -> CLASSIFY/SELECT.

Produces one row per DICOM slice of the SELECTED series (flag `selected`), plus a
per-(patient,view) view. Dedup is by SOPInstanceUID (some exports duplicate every
slice under a second filename). One exam per patient (the study covering the most
views). One series per plane (fat-sat PD preferred).
"""
import numpy as np, pandas as pd
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C


def _classify(desc):
    d = desc.lower()
    if any(k in d for k in C.ACL_KEYWORDS): return "ACL"
    for v, kws in C.PLANE_KEYWORDS.items():
        if any(k in d for k in kws): return v
    return None

def _s(v):
    """CSV round-trips blank tags as NaN; treat missing metadata as empty string."""
    return "" if pd.isna(v) else str(v).strip()

def _keep(row):
    mod = _s(row.modality).upper()
    if mod and mod not in C.KEEP_MODALITIES: return False
    if _s(row.body_part).upper() not in C.KEEP_BODY_PARTS: return False
    text = f"{_s(row.series_desc)} {_s(row.protocol)}".lower()
    return not any(k in text for k in C.EXCLUDE_KEYWORDS)
def build_manifest(explore_df):
    df = explore_df.copy()
    df["patient_id"] = df["patient_id"].astype(str)               # numeric IDs must stay strings (paths)
    df = df[df.apply(_keep, axis=1)].copy()                       # metadata filter
    df["view"] = df.series_desc.map(_classify)
    df = df[df.view.notna()].copy()                              # classify

    n0 = len(df)                                                 # dedup by SOP within series
    df = df.drop_duplicates(["series_uid", "sop_uid"], keep="first")
    if len(df) < n0: print(f"   dedup: dropped {n0-len(df)} duplicate slices (SOPInstanceUID)")
    df = df.sort_values(["patient_id", "study_uid", "view", "series_uid", "slice_pos"])   # order

    # group by exam: keep the study per patient covering the most of the 4 views
    keep = df.groupby("patient_id").apply(
        lambda s: s.groupby("study_uid").view.nunique().idxmax()).to_dict()
    df = df[df.apply(lambda r: r.study_uid == keep[r.patient_id], axis=1)].copy()

    # select one series per (patient, view)
    info = (df.groupby(["patient_id", "view", "series_uid"])
              .agg(series_desc=("series_desc", "first"), n=("file_path", "count")).reset_index())
    info["score"] = info.series_desc.map(C.contrast_score)
    info = info.sort_values(["patient_id", "view", "score", "n"], ascending=[True, True, False, False])
    chosen = set(map(tuple, info.groupby(["patient_id", "view"]).head(1)[["patient_id", "view", "series_uid"]].values))
    df["selected"] = [(p, v, s) in chosen for p, v, s in zip(df.patient_id, df.view, df.series_uid)]
    df["slice_idx"] = df.groupby(["patient_id", "series_uid"]).cumcount()
    C.ensure_dirs(); df.to_csv(C.MANIFEST_CSV, index=False)
    return df


def coverage(df):
    return (df[df.selected].groupby(["patient_id", "view"]).size().unstack(fill_value=0)
            .reindex(columns=list(C.REQUIRED_VIEWS), fill_value=0))


def selected_files(df, pid, view):
    s = df[(df.patient_id == pid) & (df.view == view) & df.selected].sort_values("slice_pos")
    return s.file_path.tolist()


def list_patients(df):
    return sorted(df[df.selected].patient_id.unique().tolist())


if __name__ == "__main__":
    from aclprep import s1_explore
    ex = pd.read_csv(C.EXPLORE_CSV) if C.EXPLORE_CSV.exists() else s1_explore.explore()
    m = build_manifest(ex); print(coverage(m)); print("->", C.MANIFEST_CSV)
