"""
Stage: SPLIT (patient / scanner / date).

Patient-level split (no patient across splits), stratified by field strength so
1.5T/3T stay balanced. Scanner and study date are recorded per patient so you can
also do a scanner-holdout or a temporal (latest-date) test split at scale.
"""
import json
import pandas as pd
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C
from aclprep.s3_qc_convert import detect_laterality
from aclprep.s2_inventory import list_patients


def patient_table(manifest_df, ok_patients):
    rows = []
    for pid in ok_patients:
        r = manifest_df[manifest_df.patient_id == pid].iloc[0]
        rows.append(dict(patient_id=pid,
                         field_strength=str(r.field_strength),
                         scanner=f"{r.manufacturer} {r.model} {r.field_strength}T".strip(),
                         study_date=str(r.study_date),
                         laterality=detect_laterality(manifest_df, pid)))
    return pd.DataFrame(rows)


def assign(pt_df, seed=C.SPLIT_SEED):
    from sklearn.model_selection import train_test_split
    ids = pt_df.patient_id.tolist()
    strat = pt_df[C.STRATIFY_BY].tolist()
    ok_strat = pt_df[C.STRATIFY_BY].value_counts().min() >= 2
    f = C.SPLIT_FRACTIONS
    tr, rest = train_test_split(ids, test_size=f["val"] + f["test"], random_state=seed,
                                stratify=strat if ok_strat else None)
    rest_df = pt_df.set_index("patient_id").loc[rest]
    rest_strat = rest_df[C.STRATIFY_BY].tolist() if rest_df[C.STRATIFY_BY].value_counts().min() >= 2 else None
    val, test = train_test_split(rest, test_size=f["test"] / (f["val"] + f["test"]),
                                 random_state=seed, stratify=rest_strat)
    return {"train": sorted(tr), "val": sorted(val), "test": sorted(test)}


def run(manifest_df, ok_patients):
    C.ensure_dirs()
    pt = patient_table(manifest_df, ok_patients)
    split = assign(pt)
    pt["split"] = pt.patient_id.map({p: s for s, ps in split.items() for p in ps})
    json.dump(split, open(C.SPLIT_JSON, "w"), indent=2)
    pt.to_csv(C.DIR_QC / "patient_table.csv", index=False)
    return split, pt


if __name__ == "__main__":
    m = pd.read_csv(C.MANIFEST_CSV, dtype={"patient_id": str})
    split, pt = run(m, list_patients(m))
    print(pt.to_string(index=False)); print("split:", {k: len(v) for k, v in split.items()})
