"""
Stage: QC VISUALIZATION — eyeball every registration before training.

Per patient (from the cropped, voxel-aligned volumes):
  a row of SAG / COR / AX / ACL mid-slices + a SAG⊕ACL checkerboard restricted to
  the ACL extent (so you can see whether the header-placed + refined ACL lines up
  with the SAG anatomy). The slice shown is the one with the most ACL content.
Cohort:
  a montage of every patient's ACL patch, tagged with split + the ACL refine-drift
  from the register log, so a bad target registration is obvious at a glance.

Output: work/00_qc/viz/<pid>.png  and  work/00_qc/viz/_ACL_montage.png
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, SimpleITK as sitk
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from aclprep import config as C
from aclprep.s2_inventory import list_patients

VIZ_DIR = C.DIR_QC / "viz"


def _rd(pid, name):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(C.DIR_CROP / pid / f"{name}.nii.gz"), sitk.sitkFloat32))


def _nrm(a):
    p = np.percentile(a, 99) if np.any(a) else 1.0
    return np.clip(a / (p + 1e-6), 0, 1)


def _best_slice(mask):
    per = mask.reshape(mask.shape[0], -1).sum(1)
    return int(per.argmax()) if per.max() > 0 else mask.shape[0] // 2


def _acl_drift(pid):
    try:
        d = json.load(open(C.DIR_REG / pid / "register_log.json"))
        return d["views"]["ACL"].get("refine_drift", "?")
    except Exception:
        return "?"


def patient_panel(pid, split=""):
    sag, cor, ax = _rd(pid, "SAG"), _rd(pid, "COR"), _rd(pid, "AX")
    acl, mask = _rd(pid, "ACL"), _rd(pid, "ACL_mask")
    z = _best_slice(mask)
    S, A, M = _nrm(sag[z]), _nrm(acl[z]), mask[z] > 0.5
    chk = (np.indices(S.shape).sum(0) // 12) % 2
    blend = np.where(M & (chk == 1), A, S)                 # ACL tiles inside its extent, SAG elsewhere
    fig, ax_ = plt.subplots(1, 5, figsize=(18, 4))
    for a, (im, t) in zip(ax_, [(_nrm(sag[z]), "SAG"), (_nrm(cor[z]), "COR"),
                                (_nrm(ax[z]), "AX"), (A, "ACL target"),
                                (blend, "SAG⊕ACL checker")]):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=9); a.axis("off")
    fig.suptitle(f"{pid}  [{split}]   ACL refine-drift = {_acl_drift(pid)} mm   (slice z={z})", fontsize=11)
    plt.tight_layout(); VIZ_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(VIZ_DIR / f"{pid}.png", dpi=100); plt.close(fig)


def cohort_montage(patients, split_of):
    n, cols = len(patients), 5; rows = int(np.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(3 * cols, 3.2 * rows)); ax = ax.ravel()
    for i, pid in enumerate(patients):
        acl, mask = _rd(pid, "ACL"), _rd(pid, "ACL_mask")
        z = _best_slice(mask)
        ax[i].imshow(_nrm(acl[z]), cmap="gray"); ax[i].axis("off")
        ax[i].set_title(f"{pid} [{split_of.get(pid,'?')}]\ndrift {_acl_drift(pid)}mm", fontsize=8)
    for j in range(n, len(ax)): ax[j].axis("off")
    plt.tight_layout(); VIZ_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(VIZ_DIR / "_ACL_montage.png", dpi=100); plt.close(fig)


def run(patients=None, split_of=None):
    if patients is None:
        patients = sorted(p.name for p in C.DIR_CROP.iterdir() if p.is_dir())
    split_of = split_of or {}
    for pid in patients:
        patient_panel(pid, split_of.get(pid, "")); print(f"   viz {pid}")
    cohort_montage(patients, split_of)
    print("->", VIZ_DIR)
    return patients


if __name__ == "__main__":
    split_of = {}
    if C.DATASET_CSV.exists():
        df = pd.read_csv(C.DATASET_CSV, dtype={"patient_id": str})
        split_of = dict(zip(df.patient_id, df.split))
    run(split_of=split_of)
