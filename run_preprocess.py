"""
End-to-end SAG-reference ACL preprocessing.

    python run_preprocess.py            # all stages
    python run_preprocess.py --from 5   # resume from stage index (1..9)

explore -> group-by-exam/dedup/filter/classify-select -> DICOM QC -> NIfTI -> N4
-> register/resample (SAG ref; ACL global-then-local) -> normalize -> crop/mask
-> split (patient/scanner/date) -> dataset
"""
import argparse
import pandas as pd
from aclprep import config as C
from aclprep import (s1_explore, s2_inventory, s3_qc_convert, s4_n4, s5_register,
                     s6_normalize, s7_crop, s8_split, s9_dataset, s10_qc_viz)


def main(start=1):
    C.ensure_dirs()
    if start <= 1:
        print("\n[1] EXPLORE"); ex = s1_explore.explore(); s1_explore.summarize(ex)
    else:
        ex = pd.read_csv(C.EXPLORE_CSV)
    if start <= 2:
        print("\n[2] GROUP/DEDUP/FILTER/CLASSIFY/SELECT")
        manifest = s2_inventory.build_manifest(ex); print(s2_inventory.coverage(manifest))
    else:
        manifest = pd.read_csv(C.MANIFEST_CSV, dtype={"patient_id": str})

    if start <= 3:
        print("\n[3-4] DICOM QC + NIfTI"); qc, ok = s3_qc_convert.run(manifest); print(f"{len(ok)} passed")
    else:
        ok = s2_inventory.list_patients(manifest)

    if start <= 4: print("\n[5] N4");        s4_n4.run(ok)
    if start <= 5: print("\n[6] REGISTER");  s5_register.run(ok)
    if start <= 6: print("\n[7] NORMALIZE"); s6_normalize.run(ok)
    if start <= 7: print("\n[8] CROP/MASK"); s7_crop.run(ok)

    print("\n[9] SPLIT"); split, pt = s8_split.run(manifest, ok)
    print("\n[10] DATASET"); df = s9_dataset.cache_all(manifest, split, pt)
    print("\n[11] QC VIZ"); s10_qc_viz.run(ok, {r.patient_id: r.split for _, r in df.iterrows()})

    print("\nDONE ->", C.WORK_ROOT)
    print(df[["patient_id", "split", "laterality", "scanner"]].to_string(index=False))
    print("split:", {k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    main(ap.parse_args().start)
