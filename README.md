# SELO

Implementation of the **Scenario-wise Episodic Localization Operator**:
shared AP-wise CSI encoding, support-conditioned Gaussian kernels, adaptive
anchor selection, local kernel ridge regression, and episodic source learning.

The arXiv paper link will be added when available.

## Install

Python 3.11+:

```bash
python -m pip install -e ".[train]"
```

NumPy and SciPy handle inference; PyTorch is used for source training.
Use `python -m pip install -e .` for inference only.

## Data interface

Supply consistently preprocessed, real-valued CSI amplitudes with 52 subcarriers.
Dataset parsing, preprocessing and source/validation/target splits are external.

| Array | Shape | Meaning |
| --- | --- | --- |
| `x` | `(N, A, 52)` | CSI windows |
| `mask` | `(N, A)` | Boolean AP availability; missing values are ignored |
| `xy` | `(N, 2)` | Coordinates in metres |
| `ap_ids` | `(A,)` | Distinct integer physical AP IDs, in column order |

Each source scene contains training rows from one local coordinate frame.
AP inventories may differ between source scenes. Target anchors and queries
must share the same AP order; each window needs at least one available AP.
Target query coordinates are not an inference input.

## Train and localize

```python
from selo_wiloc import SourceScene, Localizer
from selo_wiloc.train import train_encoder

# Supply your own arrays; add one SourceScene per source floor/scene.
sources = [SourceScene(source_x, source_mask, source_xy, source_ap_ids)]
tau = 0.9  # Example only: fix this using source validation before training.
encoder = train_encoder(sources, tau=tau, steps=2048, seed=17)

localizer = Localizer(encoder, support_x, support_mask, support_xy, ap_ids,
                      tau=tau)
predicted_xy = localizer.predict(query_x, query_mask, ap_ids)
```

Training and inference use the same adaptive anchor-selection rule and `tau`.
The defaults use 15 supports and up to 64 disjoint queries per source episode.
Every source scene must therefore contain at least 16 training windows.
Target calibration uses labeled anchors without updating the encoder.

For file inputs, `SourceScene.from_npz(path)` reads `x`, `mask`, `xy`, `ap_ids`.
The example accepts these source files and a target NPZ containing
`support_x`, `support_mask`, `support_xy`, `query_x`, `query_mask`, `ap_ids`:

```bash
python example.py --source source_scene.npz --target target.npz --tau 0.9
python -m unittest discover -s tests -v
```

The repository contains algorithm code and synthetic tests only. Data, trained
weights, experiment outputs and comparison methods are not included.

## License

[MIT](LICENSE).
