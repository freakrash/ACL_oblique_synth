"""
Stage: 2.5D SLICE-STACK FRAMING — the one piece MONAI has no drop-in for.

"Sample a slice, take its neighbours as channels" is a framing choice, not a
medical-imaging primitive, so it needs a real transform, not Lambdad (which
won't pickle cleanly across num_workers>0 on macOS spawn).

(3,X,Y,Z) image + (1,X,Y,Z) ACL  ->  (3*(2k+1), Y, Z) image-stack + (1,Y,Z) ACL,
at a slice index along C.SLICE_AXIS. Edge slices are clamped (the boundary
slice repeats), not zero-padded -- padding would teach the model that black
neighbours are normal.
"""
import torch
from monai.transforms import MapTransform, RandomizableTransform

from .. import config as C


class SagittalStackd(MapTransform):
    """Deterministic: takes an explicit index. Use for full-coverage val/test."""

    def __init__(self, keys=("image", "ACL"), image_key="image", k=None):
        super().__init__(keys)
        self.image_key = image_key
        self.k = C.NEIGHBOURS_K if k is None else k
        self.spatial_dim = C.SLICE_AXIS + 1  # +1: dim 0 of every tensor here is channel

    def __call__(self, data, index: int):
        d = dict(data)
        for key in self.key_iterator(d):
            t = d[key]
            n = t.shape[self.spatial_dim]
            i = min(max(index, 0), n - 1)
            if key == self.image_key:
                idxs = [min(max(i + o, 0), n - 1) for o in range(-self.k, self.k + 1)]
                slabs = [t.select(self.spatial_dim, j) for j in idxs]   # each (C,Y,Z)
                d[key] = torch.cat(slabs, dim=0)                        # (C*(2k+1),Y,Z)
            else:
                d[key] = t.select(self.spatial_dim, i)                  # (C,Y,Z)
        return d

    def n_slices(self, data) -> int:
        return data[self.image_key].shape[self.spatial_dim]


class RandSagittalStackd(RandomizableTransform, MapTransform):
    """Random: MONAI's PatchDataset requires patch_func(volume) to return a
    LIST of `samples_per_image` patches per call (checked against the
    installed monai.data.PatchDataset source, not assumed from the plan's
    pseudocode) -- so calling this samples that many random indices at once,
    each applied identically to every key so image/ACL never drift apart.
    """

    def __init__(self, keys=("image", "ACL"), image_key="image", k=None,
                 samples_per_image: int = None):
        MapTransform.__init__(self, keys)
        RandomizableTransform.__init__(self)
        self._stack = SagittalStackd(keys=keys, image_key=image_key, k=k)
        self.samples_per_image = C.SLICES_PER_VOL if samples_per_image is None else samples_per_image

    def randomize(self, n: int):
        return int(self.R.randint(0, n))  # self.R is np.random.RandomState, not Generator

    def __call__(self, data):
        n = self._stack.n_slices(data)
        return [self._stack(data, self.randomize(n)) for _ in range(self.samples_per_image)]
