"""Episodic SELO training on user-supplied source scenes."""

import math

import numpy as np
import torch
from torch import nn

from .data import SourceScene
from .encoder import Encoder, LAYER_SHAPES

SUPPORTS = 15
MAX_QUERIES = 64
RIDGE = 0.005
BANDWIDTH_FLOOR = 1e-4
COORDINATE_UNIT = 20.0
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01


class SourceEncoder(nn.Module):
    """Shared AP-wise network used by the differentiable source operator."""

    def __init__(self):
        super().__init__()
        layers = []
        for i, (outputs, inputs) in enumerate(LAYER_SHAPES):
            layers.append(nn.Linear(inputs, outputs))
            if i < len(LAYER_SHAPES) - 1:
                layers.append(nn.GELU())
        self.spectrum = nn.Sequential(*layers)

    def forward(self, x, mask):
        visible = mask[..., None]
        x = torch.where(visible, x, torch.zeros_like(x))
        level = x.mean(dim=-1, keepdim=True)
        features = torch.cat(((x - level) * visible, level * visible), dim=-1)
        embedding = self.spectrum(features) * visible
        return embedding.flatten(1) / math.sqrt(x.shape[1] * embedding.shape[-1])

    def to_encoder(self):
        """Detach the learned layers for NumPy/SciPy inference."""
        return Encoder([(layer.weight.detach().cpu().numpy(),
                         layer.bias.detach().cpu().numpy())
                        for layer in self.spectrum[::2]])


def squared_distance(a, b):
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square()


def episode_prediction(encoder, support_x, support_mask, support_xy,
                       query_x, query_mask, *, tau):
    """Predict with the same adaptive subset rule as target localization."""
    from .local_training import local_prediction

    prediction, _ = local_prediction(encoder(support_x, support_mask),
                                    encoder(query_x, query_mask), support_xy, tau)
    return prediction


def point_loss(prediction, truth):
    errors = (prediction - truth) / COORDINATE_UNIT
    return (errors.square().sum(dim=-1) + 1e-6).sqrt().mean()


def episode(size, rng, supports=SUPPORTS, max_queries=MAX_QUERIES):
    """Sample disjoint rows and one shared coordinate rotation/reflection."""
    if supports < 1 or max_queries < 1 or size <= supports:
        raise ValueError("A source scene needs supports plus at least one query")
    order = rng.permutation(size)
    support, remaining = order[:supports], order[supports:]
    query = rng.choice(remaining, size=min(max_queries, len(remaining)), replace=False)
    angle = float(rng.uniform(-math.pi, math.pi))
    sign = float(rng.choice([-1, 1]))
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[cosine, -sine], [sign * sine, sign * cosine]], dtype=np.float32)
    return support, query, rotation


def train_encoder(scenes, *, tau, steps=2048, seed=17, device="auto",
                  supports=SUPPORTS, max_queries=MAX_QUERIES):
    """Return an Encoder trained only on the supplied source pools.

    Each SourceScene contains training rows from one coordinate frame. The
    caller defines the source/validation/target split before passing arrays.
    Fix tau using source validation and reuse it unchanged at deployment.
    This function writes no checkpoints, logs or experiment results.
    """
    if not 0 < tau <= 1:
        raise ValueError("tau must belong to (0, 1]")
    for name, value in (("steps", steps), ("supports", supports), ("max_queries", max_queries)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    scenes = tuple(scenes)
    if not scenes or not all(isinstance(s, SourceScene) for s in scenes):
        raise ValueError("Provide at least one SourceScene")
    if any(len(s.x) <= supports for s in scenes):
        raise ValueError("Each source scene needs supports plus at least one query")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Use cpu or an available cuda device")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    encoder = SourceEncoder().to(device=device, dtype=torch.float32)
    encoder.train()
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)
    for step in range(1, steps + 1):
        scene = scenes[int(rng.integers(len(scenes)))]
        support, query, rotation = episode(len(scene.x), rng, supports, max_queries)

        def radio(indices):
            return (torch.as_tensor(scene.x[indices], device=device),
                    torch.as_tensor(scene.mask[indices], device=device))

        support_x, support_mask = radio(support)
        query_x, query_mask = radio(query)
        support_xy = torch.as_tensor(scene.xy[support] @ rotation, device=device)
        truth = torch.as_tensor(scene.xy[query] @ rotation, device=device)
        optimizer.zero_grad(set_to_none=True)
        prediction = episode_prediction(encoder, support_x, support_mask, support_xy,
                                        query_x, query_mask, tau=tau)
        loss = point_loss(prediction, truth)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite source point loss")
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        rate = LEARNING_RATE * (0.1 + 0.45 * (1 + math.cos(math.pi * step / steps)))
        for group in optimizer.param_groups:
            group["lr"] = rate
    return encoder.to_encoder()
