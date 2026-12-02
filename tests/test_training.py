"""Synthetic episode, missing-data and differentiable training checks."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from selo_wiloc import Encoder, Localizer, SourceScene

if find_spec("torch") is not None:
    import torch
    from selo_wiloc.train import SourceEncoder, episode, episode_prediction, point_loss, train_encoder


@unittest.skipUnless(find_spec("torch") is not None, "Install the [train] extra")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.rng = np.random.default_rng(43)

    def test_disjoint_sampling_and_rotation(self):
        support, query, rotation = episode(101, self.rng)
        self.assertEqual(len(support), 15)
        self.assertEqual(len(query), 64)
        self.assertFalse(np.intersect1d(support, query).size)
        self.assertTrue(np.isin(np.r_[support, query], np.arange(101)).all())
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(2), atol=1e-7)
        with self.assertRaises(ValueError):
            episode(15, self.rng)

    def test_gradients_masking_and_numpy_encoder(self):
        encoder = SourceEncoder()
        x = torch.randn(21, 2, 52)
        mask = torch.ones(21, 2, dtype=torch.bool)
        mask[::3, 0] = False
        x[~mask] = float("nan")
        xy = torch.randn(21, 2)
        prediction = episode_prediction(encoder, x[:15], mask[:15], xy[:15], x[15:], mask[15:], tau=.24)
        loss = point_loss(prediction, xy[15:])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in encoder.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in encoder.parameters()), 0)
        with torch.no_grad():
            expected = encoder(x, mask).numpy()
        actual = encoder.to_encoder().encode(x.numpy(), mask.numpy())
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

    def test_array_only_training_and_target_interface(self):
        scenes = [SourceScene(self.rng.normal(size=(21, aps, 52)),
                              np.ones((21, aps), dtype=bool),
                              self.rng.normal(size=(21, 2)), np.arange(aps))
                  for aps in (2, 3)]
        # Array training must neither load a hidden dataset nor save artifacts.
        with patch("numpy.load", side_effect=AssertionError("Unexpected file read")), \
             patch("numpy.savez_compressed", side_effect=AssertionError("Unexpected file write")):
            encoder = train_encoder(scenes, tau=.24, steps=2, device="cpu")
        self.assertIsInstance(encoder, Encoder)
        scene = scenes[0]
        localizer = Localizer(encoder, scene.x[:15], scene.mask[:15], scene.xy[:15],
                              scene.ap_ids, tau=.24)
        points = localizer.predict(scene.x[15:], scene.mask[15:], scene.ap_ids)
        self.assertEqual(points.shape, (6, 2))
        self.assertTrue(np.isfinite(points).all())
        for kwargs in ({"tau": 0}, {"tau": .2, "steps": 0}, {"tau": .2, "supports": 21}):
            with self.assertRaises(ValueError):
                train_encoder(scenes, **kwargs)


if __name__ == "__main__":
    unittest.main()
