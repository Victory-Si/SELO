"""SELO shared AP encoder for preprocessed 52-subcarrier CSI windows."""

from pathlib import Path

import numpy as np
from scipy.special import erf

LAYER_SHAPES = ((128, 53), (128, 128), (32, 128))


def validate_radio(x, mask, ap_ids):
    """Validate one or more windows in one registered physical AP order."""
    x, mask, ap_ids = np.asarray(x), np.asarray(mask), np.asarray(ap_ids)
    if x.ndim != 3 or x.shape[2] != 52 or x.shape[1] == 0:
        raise ValueError("CSI must have shape (windows, APs, 52)")
    if x.dtype.kind not in "fiu":
        raise ValueError("CSI amplitudes must be real numeric values")
    if mask.shape != x.shape[:2] or mask.dtype != np.bool_:
        raise ValueError("Mask must be boolean with shape (windows, APs)")
    if ap_ids.shape != (x.shape[1],) or not np.issubdtype(ap_ids.dtype, np.integer):
        raise ValueError("Provide one integer ID per AP column")
    if len(np.unique(ap_ids)) != len(ap_ids):
        raise ValueError("AP IDs must be distinct")
    if not mask.any(axis=1).all() or not np.isfinite(x[mask]).all():
        raise ValueError("Each window must have visible, finite CSI")
    return x, mask, ap_ids


class Encoder:
    """Three shared affine layers with exact GELU and masked AP concatenation."""

    def __init__(self, layers):
        if len(layers) != len(LAYER_SHAPES):
            raise ValueError("Expected three encoder layers")
        self._layers = []
        for (weight, bias), shape in zip(layers, LAYER_SHAPES):
            weight = np.array(weight, dtype=np.float64, copy=True)
            bias = np.array(bias, dtype=np.float64, copy=True)
            if weight.shape != shape or bias.shape != (shape[0],):
                raise ValueError(f"Unexpected encoder layer shape {weight.shape}, {bias.shape}")
            if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                raise ValueError("Encoder weights and biases must be finite")
            self._layers.append((weight, bias))

    @classmethod
    def from_npz(cls, path: Path):
        """Read portable spectral weights without unpickling model objects."""
        with np.load(path, allow_pickle=False) as arrays:
            return cls([(arrays[f"weight{i}"], arrays[f"bias{i}"]) for i in range(3)])

    def save(self, path: Path):
        """Optionally save user-trained weights; keep the training tau alongside them."""
        arrays = {}
        for i, (weight, bias) in enumerate(self._layers):
            arrays[f"weight{i}"] = weight
            arrays[f"bias{i}"] = bias
        np.savez_compressed(path, **arrays)

    def encode(self, x, mask):
        """Embed an already validated batch of aligned windows."""
        output = np.zeros((*mask.shape, 32), dtype=np.float64)
        # Skipping absent rows is equivalent to masking the affine output.
        spectra = x[mask].astype(np.float64)
        level = spectra.mean(axis=1, keepdims=True)
        features = np.concatenate((spectra - level, level), axis=1)
        for i, (weight, bias) in enumerate(self._layers):
            features = features @ weight.T + bias
            if i < 2:
                features = 0.5 * features * (1.0 + erf(features / np.sqrt(2.0)))
        output[mask] = features
        return output.reshape(len(x), x.shape[1] * 32) / np.sqrt(x.shape[1] * 32)
