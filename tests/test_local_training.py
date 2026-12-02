"""Check subset selection, exact prefix predictions and gradient behavior."""

import unittest
import numpy as np

from selo_wiloc.localizer import Region

from importlib.util import find_spec

if find_spec("torch") is not None:
    import torch

if find_spec("torch") is not None:
    from selo_wiloc.local_training import local_prediction
    from selo_wiloc.local_training import neighbourhoods
    from selo_wiloc.train import (
        BANDWIDTH_FLOOR, COORDINATE_UNIT, RIDGE, squared_distance,
    )



@unittest.skipUnless(find_spec("torch") is not None, "Install the [train] extra")
class LocalTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_boundary_ties_and_full_endpoint(self):
        d = torch.tensor([[0.4, 0.2, 30.0, 0.2], [0.0, 1e4, 1e4, 1e4]])
        order, count = neighbourhoods(d, 0.20)
        self.assertEqual(order[0, :2].tolist(), [1, 3])
        self.assertEqual(count.tolist(), [2, 1])
        self.assertEqual(neighbourhoods(d, 1.0)[1].tolist(), [4, 4])

    def test_direct_submatrix_prediction_and_gradient(self):
        support = torch.randn(15, 7, dtype=torch.float64, requires_grad=True)
        query = torch.randn(19, 7, dtype=torch.float64, requires_grad=True)
        labels = torch.randn(15, 2, dtype=torch.float64)
        tau = 0.24
        actual, counts = local_prediction(support, query, labels, tau)
        d = squared_distance(support, support)
        width = d.detach()[~torch.eye(len(d), dtype=torch.bool)].median().clamp_min(BANDWIDTH_FLOOR)
        center = labels.mean(dim=0)
        reference = []
        for i, row in enumerate(squared_distance(query, support) / width):
            ordered = torch.sort(row.detach()).values
            mass = torch.softmax(-ordered, dim=0).cumsum(dim=0)
            count = int(torch.searchsorted(mass, tau))
            indices = torch.where(row.detach() <= ordered[count])[0]
            self.assertEqual(len(indices), int(counts[i]))
            gram = torch.exp(-d[indices[:, None], indices] / width)
            offsets = (labels[indices] - center) / COORDINATE_UNIT
            coeff = torch.linalg.solve(gram + RIDGE * torch.eye(len(indices)), offsets)
            reference.append(center + COORDINATE_UNIT * torch.exp(-row[indices]) @ coeff)
        reference = torch.stack(reference)
        torch.testing.assert_close(actual, reference, atol=1e-8, rtol=0)
        gradients = torch.autograd.grad(actual.square().sum(), (support, query), retain_graph=True)
        expected = torch.autograd.grad(reference.square().sum(), (support, query))
        for a, b in zip(gradients, expected):
            torch.testing.assert_close(a, b, atol=1e-8, rtol=0)

    def test_training_matches_inference_and_single_anchor(self):
        for size in (1, 15):
            support = torch.randn(size, 7, dtype=torch.float64)
            query = torch.randn(5, 7, dtype=torch.float64)
            xy = torch.randn(size, 2, dtype=torch.float64)
            for tau in (.24, 1.0):
                actual, counts = local_prediction(support, query, xy, tau)
                expected = Region(support.numpy(), xy.numpy(), RIDGE).predict(query.numpy(), tau)
                np.testing.assert_allclose(actual.numpy(), expected, atol=1e-10, rtol=0)
                if tau == 1.0:
                    self.assertEqual(counts.tolist(), [size] * 5)

    def test_unselected_embedding_has_no_gradient(self):
        support = torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float64, requires_grad=True)
        query = torch.tensor([[0.2]], dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([[0.0, 0.0], [3.0, 5.0], [7.0, 0.0], [9.0, 1.0]], dtype=torch.float64)
        result, count = local_prediction(support, query, labels, 0.1)
        self.assertEqual(int(count[0]), 1)
        result.sum().backward()
        self.assertGreater(float(support.grad[0].abs().max()), 1e-5)
        torch.testing.assert_close(support.grad[1:], torch.zeros_like(support.grad[1:]), atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
