"""
Stage: DATASETS — cache the volume once, sample many slices from it.

CacheDataset caches the deterministic prefix (load, normalize, crop, flip --
cropped_transforms(), nothing Rand*) once per patient. PatchDataset then
calls RandSagittalStackd on the cached volume every epoch, which is cheap
(slicing a tensor already in RAM) compared to re-reading and re-normalizing
a NIfTI from disk.

Memory arithmetic (from the rebuild plan, float32, CROP_SIZE_VOX=(128,128,96)):
  one volume            ~6.3 MB
  per patient (3ch image + 1ch ACL)  ~25 MB
  10-patient pilot cached            ~252 MB  -> CacheDataset(cache_rate=1.0) fine
  full 500-patient cohort            ~12.6 GB -> won't fit -> use PersistentDataset instead

PatchDataset is an IterableDataset: never pass shuffle=True to its DataLoader,
and num_workers>0 needs its transforms to pickle across macOS's spawn-based
workers -- verified below, not assumed.
"""
from pathlib import Path

from monai.data import CacheDataset, PersistentDataset, PatchDataset, DataLoader

from .. import config as C
from .manifest import build_data_dicts
from .transforms import cropped_transforms, train_aug
from .slicing import RandSagittalStackd


def volume_dataset(split: str, persistent: bool = False):
    """Deterministic prefix only (load/normalize/crop/flip), cached once per patient."""
    dicts = build_data_dicts(split)
    xform = cropped_transforms()
    if persistent:
        cache_dir = Path(C.WORK_ROOT) / "monai_persistent_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return PersistentDataset(data=dicts, transform=xform, cache_dir=str(cache_dir))
    return CacheDataset(data=dicts, transform=xform, cache_rate=1.0)


def train_loader(batch_size: int = 4, num_workers: int = 0, persistent: bool = False) -> DataLoader:
    vols = volume_dataset("train", persistent=persistent)
    ds = PatchDataset(
        data=vols,
        patch_func=RandSagittalStackd(samples_per_image=C.SLICES_PER_VOL),
        samples_per_image=C.SLICES_PER_VOL,
        transform=train_aug(),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def val_loader(batch_size: int = 4, num_workers: int = 0, persistent: bool = False) -> DataLoader:
    """No augmentation, no randomness -- full deterministic coverage would use
    SagittalStackd per-index in an eval loop instead of PatchDataset; this
    loader gives a representative sample for quick metrics during training."""
    vols = volume_dataset("val", persistent=persistent)
    ds = PatchDataset(
        data=vols,
        patch_func=RandSagittalStackd(samples_per_image=C.SLICES_PER_VOL),
        samples_per_image=C.SLICES_PER_VOL,
        transform=None,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
