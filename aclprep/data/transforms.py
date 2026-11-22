"""
Stage: DETERMINISTIC COMPOSE — replaces s6_normalize.py + s7_crop.py.

No Rand* transform anywhere in `volume_transforms()`. That is what makes it
the cacheable prefix CacheDataset can cache once per patient (see loaders.py).
Everything past this file's `train_aug()` is randomized and must run per-epoch,
never cached.
"""
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    ScaleIntensityRangePercentilesd, ConcatItemsd, SelectItemsd,
    CropForegroundd, ResizeWithPadOrCropd, MapTransform,
    RandAffined, RandRicianNoised, RandAdjustContrastd,
)
import torch

from .. import config as C

V = ["SAG", "COR", "AX"]
ALL = V + ["ACL"]


def _select_fg(x):
    """CropForegroundd's select_fn. Module-level (not a lambda) so it pickles
    across spawn-based DataLoader workers on macOS -- a lambda here breaks
    num_workers>0 with an unpicklable-local-object error (verified). Values
    live in [-1,1] after ScaleIntensityRangePercentilesd, so we test
    magnitude, not the default is_positive."""
    return x.abs() > 1e-4


class CentroidCropd(MapTransform):
    """Crop centered on source_key's foreground CENTROID (mean voxel coordinate
    of |x|>eps), matching s7_crop.py's _centroid() exactly -- NOT the bounding-
    box center CropForegroundd uses. The two coincide only when the foreground
    is symmetric; offered as the closer-parity alternative to CropForegroundd,
    since the plan says to check that assumption rather than take either one
    for granted.
    """

    def __init__(self, keys, source_key, spatial_size):
        super().__init__(keys)
        self.source_key = source_key
        self.spatial_size = spatial_size

    def __call__(self, data):
        d = dict(data)
        src = d[self.source_key][0]  # drop channel dim -> (X,Y,Z)
        mask = src.abs() > 1e-4
        if mask.any():
            coords = torch.nonzero(mask, as_tuple=False).float()
            center = coords.mean(dim=0)
        else:
            center = torch.tensor([s / 2 for s in src.shape])

        starts = [int(round(float(c) - s / 2)) for c, s in zip(center, self.spatial_size)]
        for key in self.key_iterator(d):
            t = d[key]  # (C, X, Y, Z)
            out = torch.zeros((t.shape[0], *self.spatial_size), dtype=t.dtype)
            src_slices, dst_slices = [], []
            for dim, (st, sz) in enumerate(zip(starts, self.spatial_size)):
                src_lo, src_hi = max(0, st), min(t.shape[dim + 1], st + sz)
                dst_lo = src_lo - st
                src_slices.append(slice(src_lo, src_hi))
                dst_slices.append(slice(dst_lo, dst_lo + (src_hi - src_lo)))
            out[(slice(None), *dst_slices)] = t[(slice(None), *src_slices)]
            d[key] = out
        return d


class LateralityFlipd(MapTransform):
    """Deterministic L-R flip driven by the manifest's `flip_lr` field.

    Orientationd already ran by the time this executes, so axis
    C.SLICE_AXIS + 1 (index 0 is the channel dim) is reliably the R-L axis
    for every patient regardless of how the scanner stored it.
    """

    def __init__(self, keys, flip_key="flip_lr"):
        super().__init__(keys)
        self.flip_key = flip_key
        self.spatial_axis = C.SLICE_AXIS

    def __call__(self, data):
        d = dict(data)
        if not d.get(self.flip_key, False):
            return d
        for key in self.key_iterator(d):
            d[key] = torch.flip(d[key], dims=[self.spatial_axis + 1])
        return d


def volume_transforms() -> Compose:
    """Load -> channel-first -> RAS -> percentile-rescale -> concat -> select.

    Normalizes BEFORE cropping (step 04 adds the crop after this), matching
    s6's behaviour of running on the full registered volume: percentiles
    computed over a crop are not the same percentiles as over the whole FOV.
    """
    return Compose([
        LoadImaged(keys=ALL, image_only=False),
        EnsureChannelFirstd(keys=ALL),
        Orientationd(keys=ALL, axcodes="RAS"),
        ScaleIntensityRangePercentilesd(
            keys=ALL, lower=1.0, upper=99.0,
            b_min=C.VALUE_RANGE[0], b_max=C.VALUE_RANGE[1], clip=True, channel_wise=True,
        ),
        ConcatItemsd(keys=V, name="image", dim=0),
        SelectItemsd(keys=["image", "ACL", "patient_id", "flip_lr"]),
    ])


def cropped_transforms(crop_mode: str = "bbox") -> Compose:
    """volume_transforms() + fixed (128,128,96) ACL-centered crop + laterality flip.

    crop_mode="bbox" (default, per the plan): CropForegroundd + ResizeWithPadOrCropd,
    centers on the ACL's bounding box.
    crop_mode="centroid": CentroidCropd, centers on the foreground centroid
    exactly like the old s7_crop.py.

    Measured (test_parity.py), not assumed: bbox vs centroid gave near-identical
    parity against the old materialized 05_cropped output (rho within 0.001-0.03
    of each other per patient) -- this cohort's ACL foreground is close enough to
    symmetric that the plan's predicted bbox/centroid divergence does not explain
    the residual ~0.90-0.97 rho (vs >0.99 pre-crop). The actual remaining cause,
    also verified: ScaleIntensityRangePercentilesd computes its clip percentiles
    over the WHOLE volume (checked against the MONAI 1.6.0 source), while
    s6_normalize.py's clip_zscore() computes them over foreground only
    (`a[a>0]`) -- registered volumes carry a lot of zero-padding background, so
    the two pipelines clip at different intensity thresholds. Both crop_mode
    options are kept since they're cheap and the choice may matter for other
    cohorts; the percentile-scope mismatch is the one actually worth fixing if
    tighter parity to the old pipeline is needed.
    """
    # CROP_SIZE_VOX is (x,y,z) in the OLD raw-SimpleITK-array convention
    # (see s7_crop.py). After Orientationd(axcodes="RAS") the axis order is
    # permuted -- empirically the R-L axis (the smallest extent, config's
    # "z") lands at spatial position 0, not 2. Reversing the tuple maps it
    # correctly; this is the axis-order porting bug called out in the plan.
    spatial_size = tuple(reversed(C.CROP_SIZE_VOX))

    t = volume_transforms()
    if crop_mode == "bbox":
        crop_steps = [
            CropForegroundd(keys=["image", "ACL"], source_key="ACL", select_fn=_select_fg),
            ResizeWithPadOrCropd(keys=["image", "ACL"], spatial_size=spatial_size),
        ]
    elif crop_mode == "centroid":
        crop_steps = [CentroidCropd(keys=["image", "ACL"], source_key="ACL", spatial_size=spatial_size)]
    else:
        raise ValueError(f"crop_mode must be 'bbox' or 'centroid', got {crop_mode!r}")

    t.transforms = list(t.transforms) + crop_steps + [LateralityFlipd(keys=["image", "ACL"])]
    return t


def train_aug() -> Compose:
    """Randomized augmentation -- train split only, run through PatchDataset's
    `transform` arg in loaders.py, which means it runs AFTER RandSagittalStackd
    slicing, on already-2D (C,H,W) patches, not on the 3D volume. Ranges are
    2-tuples/scalars accordingly: MONAI silently truncates 3-tuples to fit
    whatever spatial dims are present instead of erroring, so a 3D-shaped
    RandAffined here would run without crashing while quietly not doing what
    its rotate_range/translate_range values claim -- verified against real
    (9,128,128) patches, not assumed from the plan's 3D pseudocode.

    Spatial transforms take every key with identical parameters (voxel
    correspondence). Intensity transforms take keys=["image"] only -- never
    perturb the target, or the generator learns to reproduce a corruption
    that was never in the scanner.
    """
    return Compose([
        RandAffined(
            keys=["image", "ACL"], mode=("bilinear", "bilinear"),
            prob=0.5, rotate_range=(0.1,), translate_range=(4, 4),
            scale_range=(0.05, 0.05), padding_mode="border",
        ),
        RandRicianNoised(keys=["image"], prob=0.3, std=0.02),
        RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.8, 1.2)),
    ])
