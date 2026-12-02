"""Synthetic checks for the SELO operator and external data interface."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from selo_wiloc import Encoder, Localizer, SourceScene
from selo_wiloc.encoder import LAYER_SHAPES
from selo_wiloc.localizer import Region
from selo_wiloc.routing import partition


class LocalizerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(21)
        self.encoder = Encoder([(self.rng.normal(0, .1, shape), np.zeros(shape[0]))
                                for shape in LAYER_SHAPES])
        self.x = self.rng.normal(size=(21, 2, 52))
        self.mask = np.ones((21, 2), dtype=bool)
        self.mask[::3, 0] = False
        self.xy = self.rng.normal(size=(21, 2))
        self.ids = np.array([1, 2])

    def test_exact_ties_and_full_endpoint(self):
        z = np.array([[-1.], [1.], [3.]])
        y = np.array([[0., 2.], [5., 1.], [20., 0.]])
        region = Region(z, y, .005)
        actual = region.predict(np.array([[0.]]), .2)
        matrix = region.gram[:2, :2] + .005 * np.eye(2)
        expected = region.center + np.exp(-1 / region.width) * np.linalg.solve(matrix, region.offset[:2]).sum(0)
        np.testing.assert_allclose(actual[0], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(region.predict(np.array([[1e4]]), 1)[0], region.center)
        self.assertIn(bytes([1, 1, 1]), region._coefficients)

    def test_point_batch_missing_data_and_ap_order(self):
        x = self.x.copy()
        x[~self.mask] = np.nan
        localizer = Localizer(self.encoder, x[:15], self.mask[:15], self.xy[:15], self.ids, tau=.4)
        batch = localizer.predict(x[15:], self.mask[15:], self.ids)
        points = np.vstack([localizer.predict(x[i:i+1], self.mask[i:i+1], self.ids)
                            for i in range(15, 21)])
        np.testing.assert_allclose(batch, points, atol=1e-12, rtol=0)
        x[~self.mask] = 0
        np.testing.assert_allclose(batch, localizer.predict(x[15:], self.mask[15:], self.ids), atol=1e-12)
        with self.assertRaisesRegex(ValueError, "AP IDs"):
            localizer.predict(x[15:], self.mask[15:], self.ids[::-1])
        with self.assertRaises(ValueError):
            localizer.predict(x[15:], np.zeros_like(self.mask[15:]), self.ids)
        self.assertEqual(localizer.predict(x[:0], self.mask[:0], self.ids).shape, (0, 2))

    def test_partition_permutation_and_coordinate_equivariance(self):
        positions = np.array([[0, 0], [1, 0], [2, 0], [0, 20], [1, 20], [2, 20]])
        np.testing.assert_array_equal(np.bincount(partition(positions)), [3, 3])
        z = self.rng.normal(size=(15, 4))
        q = self.rng.normal(size=(7, 4))
        xy = self.xy[:15]
        order = self.rng.permutation(15)
        expected = Region(z, xy, .005).predict(q, .4)
        actual = Region(z[order], xy[order], .005).predict(q, .4)
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
        rotation = np.array([[0., 1.], [-1., 0.]])
        offset = np.array([31., -8.])
        transformed = Region(z, xy @ rotation + offset, .005).predict(q, .4)
        np.testing.assert_allclose(transformed, expected @ rotation + offset, atol=1e-11, rtol=0)

    def test_external_scene_validation_and_portable_arrays(self):
        x = self.x.copy()
        x[~self.mask] = np.nan
        scene = SourceScene(x, self.mask, self.xy, self.ids)
        self.assertEqual(scene.x.dtype, np.float32)
        self.assertTrue(np.isfinite(scene.x).all())
        self.assertFalse(np.shares_memory(scene.x, x))
        with self.assertRaises(ValueError):
            SourceScene(x, self.mask.astype(int), self.xy, self.ids)
        with self.assertRaises(ValueError):
            SourceScene(x, self.mask, self.xy, np.array([1, 1]))
        with self.assertRaises(ValueError):
            SourceScene(x.astype(complex), self.mask, self.xy, self.ids)
        invalid = self.xy.copy()
        invalid[0, 0] = np.nan
        with self.assertRaises(ValueError):
            SourceScene(x, self.mask, invalid, self.ids)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "scene.npz"
            np.savez(data, x=x, mask=self.mask, xy=self.xy, ap_ids=self.ids)
            np.testing.assert_array_equal(SourceScene.from_npz(data).x, scene.x)
            weights = Path(tmp) / "user_encoder.npz"
            self.encoder.save(weights)
            restored = Encoder.from_npz(weights)
        np.testing.assert_array_equal(restored.encode(x, self.mask), self.encoder.encode(x, self.mask))


if __name__ == "__main__":
    unittest.main()
