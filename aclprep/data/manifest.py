"""
Stage: MANIFEST — plain list[dict] of file paths + metadata for MONAI.

Replaces s9_dataset.py's cache_all()/np.savez_compressed entirely. Reads
patient_id -> split from split.json and laterality/scanner from
patient_table.csv (both already produced by s8_split.py, unchanged), and
points each entry at work/03_registered/<pid>/ — normalization and cropping
now happen at load time in the Compose (aclprep/data/transforms.py), not on
disk in 04_normalized / 05_cropped.
"""
import json
import pandas as pd

from .. import config as C


def build_data_dicts(split: str) -> list:
    """One dict per patient in `split`, pointing into work/03_registered/<pid>/."""
    split_map = json.load(open(C.SPLIT_JSON))
    if split not in split_map:
        raise ValueError(f"unknown split '{split}', have {list(split_map)}")
    pids = split_map[split]

    pt = pd.read_csv(C.DIR_QC / "patient_table.csv", dtype={"patient_id": str})
    pt = pt.set_index("patient_id")

    data_dicts = []
    for pid in pids:
        d = C.DIR_REG / pid
        row = pt.loc[pid]
        entry = {
            "SAG": str(d / "SAG.nii.gz"),
            "COR": str(d / "COR.nii.gz"),
            "AX":  str(d / "AX.nii.gz"),
            "ACL": str(d / "ACL.nii.gz"),
            "patient_id": pid,
            "flip_lr": bool(row["laterality"] == "L"),
            "scanner": str(row["scanner"]),
        }
        data_dicts.append(entry)
    return data_dicts


def validate_manifest(split_names=("train", "val", "test")):
    """Gate: every path exists, and no patient_id appears in more than one split."""
    from pathlib import Path

    seen = {}
    all_dicts = {}
    for split in split_names:
        dicts = build_data_dicts(split)
        all_dicts[split] = dicts
        for entry in dicts:
            for key in ("SAG", "COR", "AX", "ACL"):
                p = Path(entry[key])
                if not p.exists():
                    raise FileNotFoundError(f"[{split}] {entry['patient_id']}: missing {key} -> {p}")
            pid = entry["patient_id"]
            if pid in seen:
                raise AssertionError(f"patient {pid} appears in both '{seen[pid]}' and '{split}' splits")
            seen[pid] = split

    counts = {s: len(d) for s, d in all_dicts.items()}
    print(f"manifest OK: {counts}, {len(seen)} unique patients, no path missing, no split leakage")
    return all_dicts


if __name__ == "__main__":
    validate_manifest()
