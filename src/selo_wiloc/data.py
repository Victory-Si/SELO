"""Array input interface; dataset parsing and split construction stay external."""

from dataclasses import dataclass

import numpy as np

from .encoder import validate_radio


@dataclass(frozen=True)
class SourceScene:
    """Training-only rows from one scene, with coordinates in metres.

    x: real preprocessed CSI amplitudes, (N, A, 52).
    mask: AP availability, boolean (N, A).
    xy: local coordinates, (N, 2).
    ap_ids: distinct physical AP identifiers, integer (A,).
    AP inventories and coordinate frames may differ between scenes.
    """

    x: np.ndarray
    mask: np.ndarray
    xy: np.ndarray
    ap_ids: np.ndarray

    def __post_init__(self):
        x, mask, ids = validate_radio(self.x, self.mask, self.ap_ids)
        xy = np.asarray(self.xy)
        if xy.dtype.kind not in "fiu" or xy.shape != (len(x), 2) or not len(x):
            raise ValueError("Source coordinates must have real shape (N, 2), with N > 0")
        with np.errstate(over="ignore"):
            x = np.array(np.where(mask[..., None], x, 0), dtype=np.float32, copy=True)
            xy = np.array(xy, dtype=np.float32, copy=True)
        if not np.isfinite(x).all() or not np.isfinite(xy).all():
            raise ValueError("Source values must be finite and representable as float32")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "mask", mask.copy())
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "ap_ids", ids.copy())

    @classmethod
    def from_npz(cls, path):
        """Load user data containing x, mask, xy and ap_ids, without pickle."""
        with np.load(path, allow_pickle=False) as arrays:
            return cls(*(arrays[key] for key in ("x", "mask", "xy", "ap_ids")))
