"""Differentiable adaptive Gaussian KRR for a SELO source episode."""

import torch

from .train import BANDWIDTH_FLOOR, COORDINATE_UNIT, RIDGE, squared_distance


def neighbourhoods(scaled_distance, tau):
    """Return each query's sorted anchors and tied-inclusive prefix length."""
    if not 0 < tau <= 1:
        raise ValueError("tau must be in (0, 1]")
    # The subset decision is discrete. Gradients pass through the selected
    # kernel and KRR solve, with the current selection treated as fixed.
    ordered, order = torch.sort(scaled_distance.detach(), dim=-1, stable=True)
    if tau == 1.0:
        return order, torch.full_like(order[:, 0], ordered.shape[-1])
    mass = torch.exp(-(ordered.double() - ordered[:, :1].double())).cumsum(dim=-1)
    cumulative = mass / mass[:, -1:]
    rank = 1 + (cumulative[:, :-1] < tau).sum(dim=-1)
    cutoff = ordered.gather(1, (rank - 1)[:, None])
    return order, (ordered <= cutoff).sum(dim=-1)


def local_prediction(support, query, support_xy, tau):
    """Predict queries using a kernel submatrix and full-support center."""
    distance = squared_distance(support, support)
    off = ~torch.eye(len(support), dtype=torch.bool, device=support.device)
    bandwidth = (distance.detach()[off].median().clamp_min(BANDWIDTH_FLOOR)
                 if len(support) > 1 else distance.new_tensor(BANDWIDTH_FLOOR))
    query_distance = squared_distance(query, support) / bandwidth
    order, count = neighbourhoods(query_distance, tau)
    gram = torch.exp(-distance / bandwidth).double()
    ridge = RIDGE * torch.eye(len(support), dtype=torch.float64, device=support.device)
    system = gram[order[:, :, None], order[:, None, :]] + ridge
    lower = torch.linalg.cholesky(system)

    center = support_xy.mean(dim=0)
    offsets = ((support_xy - center) / COORDINATE_UNIT).double()
    cross = torch.exp(-query_distance).gather(1, order).double()
    rhs = torch.cat((cross[..., None], offsets[order]), dim=-1)
    triangular = torch.linalg.solve_triangular(lower, rhs, upper=False)

    # Each leading block of L is the Cholesky factor of the corresponding
    # principal submatrix. Its forward solve uses only that prefix. Therefore
    # dotting the first m solved entries computes exactly k_J^T A_J^(-1) Y_J.
    products = triangular[..., :1] * triangular[..., 1:]
    prefix = products.cumsum(dim=1)
    points = prefix[torch.arange(len(query), device=query.device), count - 1]
    return center + COORDINATE_UNIT * points.to(center.dtype), count
