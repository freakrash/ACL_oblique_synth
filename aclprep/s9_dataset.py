"""
Stage: DATASET — cache tensors + torch Dataset.

Caches each patient's cropped views into one npz: inputs (3,Z,Y,X)=SAG,COR,AX,
target (1,Z,Y,X)=ACL, mask (1,Z,Y,X). Writes a manifest with split/scanner/date/
laterality. ACLDataset serves patches for a 3D PatchGAN (train) or full volumes.
"""
import json
import numpy as np, pandas as pd, SimpleITK as sitk
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C


def cache_all(manifest_df, split, pt_df):
    C.ensure_dirs()
    lat = dict(zip(pt_df.patient_id, pt_df.laterality))
    scan = dict(zip(pt_df.patient_id, pt_df.scanner))
    date = dict(zip(pt_df.patient_id, pt_df.study_date))
    which = {p: s for s, ps in split.items() for p in ps}
    rows = []
    for pid in sorted(which):
        d = C.DIR_CROP / pid
        rd = lambda v: sitk.GetArrayFromImage(sitk.ReadImage(str(d / f"{v}.nii.gz"), sitk.sitkFloat32))
        inputs = np.stack([rd(v) for v in C.INPUT_VIEWS], 0).astype(np.float32)
        target = rd(C.TARGET_VIEW)[None].astype(np.float32)
        mask = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "ACL_mask.nii.gz")))[None].astype(np.float32)
        npz = C.DIR_CACHE / f"{pid}.npz"
        np.savez_compressed(npz, inputs=inputs, target=target, mask=mask)
        rows.append(dict(patient_id=pid, npz_path=str(npz), split=which[pid],
                         laterality=lat[pid], scanner=scan[pid], study_date=date[pid],
                         cls=C.UNKNOWN_CLASS, phase1_normal=None))
        print(f"   cache {pid} [{which[pid]}]")
    df = pd.DataFrame(rows); df.to_csv(C.DATASET_CSV, index=False)
    return df


def make_dataset_class():
    import torch
    from torch.utils.data import Dataset

    class ACLDataset(Dataset):
        def __init__(self, split, patch_size=None, augment=None):
            self.df = pd.read_csv(C.DATASET_CSV, dtype={"patient_id": str})
            self.df = self.df[self.df.split == split].reset_index(drop=True)
            self.patch = patch_size
            self.augment = (split == "train") if augment is None else augment

        def __len__(self): return len(self.df)

        def _rand_patch(self, inp, tgt, msk):
            _, Z, Y, X = inp.shape; pz, py, px = self.patch
            z = np.random.randint(0, max(1, Z - pz + 1)); y = np.random.randint(0, max(1, Y - py + 1)); x = np.random.randint(0, max(1, X - px + 1))
            sl = (slice(z, z + pz), slice(y, y + py), slice(x, x + px))
            return inp[(slice(None), *sl)], tgt[(slice(None), *sl)], msk[(slice(None), *sl)]

        def __getitem__(self, i):
            r = self.df.iloc[i]; d = np.load(r.npz_path)
            inp, tgt, msk = d["inputs"], d["target"], d["mask"]
            if self.patch is not None:
                inp, tgt, msk = self._rand_patch(inp, tgt, msk)
            if self.augment and np.random.rand() < 0.5:                 # light intensity jitter on inputs only
                inp = inp * np.random.uniform(0.95, 1.05)
            return {"inputs": torch.from_numpy(np.ascontiguousarray(inp)),
                    "target": torch.from_numpy(np.ascontiguousarray(tgt)),
                    "mask":   torch.from_numpy(np.ascontiguousarray(msk)),
                    "patient_id": r.patient_id, "cls": r.cls}

    return ACLDataset


if __name__ == "__main__":
    m = pd.read_csv(C.MANIFEST_CSV, dtype={"patient_id": str})
    split = json.load(open(C.SPLIT_JSON)); pt = pd.read_csv(C.DIR_QC / "patient_table.csv", dtype={"patient_id": str})
    df = cache_all(m, split, pt); print(df[["patient_id", "split", "scanner"]].to_string(index=False))
