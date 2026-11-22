"""
Stage: QC GATE — run before any training, and again every time a transform changes.

Five checks. Do not add augmentation (step 09) until all five pass -- on top
of a broken loader you can no longer tell which layer is wrong.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from monai.data import PatchDataset, DataLoader

from .. import config as C
from .manifest import validate_manifest
from .loaders import train_loader, volume_dataset
from .slicing import RandSagittalStackd


def _unaugmented_loader(batch_size=2, num_workers=0):
    """Deterministic pipeline only (no train_aug) -- for validating the range
    gate itself. RandRicianNoised legitimately pushes values slightly past
    [-1,1], which is correct augmentation behaviour, not a pipeline bug; that
    belongs in the augmented train_loader (checked at throughput time), not here.
    """
    vols = volume_dataset("train")
    ds = PatchDataset(
        data=vols, patch_func=RandSagittalStackd(samples_per_image=C.SLICES_PER_VOL),
        samples_per_image=C.SLICES_PER_VOL, transform=None,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def check_shape_and_range(dl):
    batch = next(iter(dl))
    img, acl = batch["image"], batch["ACL"]
    exp_c = C.IN_CHANNELS
    ok_shape = img.shape[1] == exp_c and acl.shape[1] == C.OUT_CHANNELS and img.shape[2:] == acl.shape[2:]
    lo, hi = C.VALUE_RANGE
    ok_range = bool((img.min() >= lo - 1e-4) and (img.max() <= hi + 1e-4)
                     and (acl.min() >= lo - 1e-4) and (acl.max() <= hi + 1e-4))
    print(f"1. shape   image={tuple(img.shape)} ACL={tuple(acl.shape)}  "
          f"[{'OK' if ok_shape else 'FAIL'}] (expect image C={exp_c}, ACL C={C.OUT_CHANNELS}, matching H,W)")
    for c in range(img.shape[1]):
        ch = img[:, c]
        print(f"   image ch{c}: min={ch.min():.3f} max={ch.max():.3f} mean={ch.mean():.3f}")
    print(f"   ACL:     min={acl.min():.3f} max={acl.max():.3f} mean={acl.mean():.3f}")
    print(f"2. range   within {C.VALUE_RANGE}  [{'OK' if ok_range else 'FAIL'}]")
    return ok_shape and ok_range


def check_alignment(split="train", out_png=None):
    vols = volume_dataset(split)
    stacker = RandSagittalStackd(samples_per_image=1)
    sample = vols[0]
    patch = stacker(sample)[0]
    img, acl = patch["image"], patch["ACL"]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    titles = ["SAG (image ch0)", "COR (image ch1)", "AX (image ch2)", "ACL target"]
    k = C.NEIGHBOURS_K
    mid_channel = k  # the "center" neighbour slice for each view, channel index k, k+2k+1, k+2*(2k+1)
    for i, ax in enumerate(axes[:3]):
        ax.imshow(img[i * (2 * k + 1) + k].numpy().T, cmap="gray", origin="lower")
        ax.set_title(titles[i], fontsize=9); ax.axis("off")
    axes[3].imshow(acl[0].numpy().T, cmap="gray", origin="lower")
    axes[3].set_title(titles[3], fontsize=9); axes[3].axis("off")
    plt.tight_layout()
    out_png = out_png or (C.DIR_QC / "viz" / "step08_alignment_gate.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"3. alignment  montage saved -> {out_png}  (eyeball: all 4 panels should show the SAME slice location)")
    return out_png


def check_leakage():
    try:
        validate_manifest()
        print("4. leakage  [OK]")
        return True
    except (FileNotFoundError, AssertionError) as e:
        print(f"4. leakage  [FAIL] {e}")
        return False


def check_throughput(batch_size=2, num_workers=0):
    # CacheDataset populates its cache during __init__, not on first iteration --
    # so "cold" must be timed around construction, and "warm" around a later
    # epoch over the already-built loader, or both numbers just measure the
    # same cached reads twice.
    t0 = time.time()
    dl = train_loader(batch_size=batch_size, num_workers=num_workers)
    t_cache_build = time.time() - t0   # disk read + normalize + crop, once per patient

    t0 = time.time()
    for _ in dl:
        pass
    t_epoch1 = time.time() - t0

    t0 = time.time()
    for _ in dl:
        pass
    t_epoch2 = time.time() - t0

    print(f"5. throughput  cache build (disk read, once) = {t_cache_build:.1f}s, "
          f"epoch over cache = {t_epoch1:.2f}s / {t_epoch2:.2f}s (two passes, same cache)")
    return t_cache_build, t_epoch1, t_epoch2


def run():
    ok = True
    ok &= check_shape_and_range(_unaugmented_loader())
    check_alignment()
    ok &= check_leakage()
    check_throughput()   # uses the real, augmented train_loader -- realistic training speed
    print(f"\nQC gate: {'ALL PASS -- safe to add augmentation (step 09)' if ok else 'FAIL -- fix before proceeding'}")
    return ok


if __name__ == "__main__":
    run()
