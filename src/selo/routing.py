"""Position-only support partition and independent radio-only query routing."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial.distance import cdist


def partition(xy):
    """Cut a well-separated MST edge only when both parts have >=3 positions."""
    positions, inverse = np.unique(xy, axis=0, return_inverse=True)
    if len(positions) < 6:
        return np.zeros(len(xy), dtype=int)
    tree = minimum_spanning_tree(csr_matrix(cdist(positions, positions))).tocoo()
    edges = np.argsort(tree.data, kind="stable")
    if tree.data[edges[-1]] < 2 * tree.data[edges[-2]]:
        return np.zeros(len(xy), dtype=int)
    keep = edges[:-1]
    forest = csr_matrix(
        (tree.data[keep], (tree.row[keep], tree.col[keep])), shape=tree.shape
    )
    count, labels = connected_components(forest, directed=False)
    if count != 2 or np.bincount(labels).min() < 3:
        return np.zeros(len(xy), dtype=int)
    return labels[inverse.reshape(-1)]


def fingerprints(x, mask):
    """Flatten masked spectra and an availability channel for each AP."""
    values = np.concatenate((np.where(mask[..., None], x, 0), mask[..., None]), axis=2)
    return values.reshape(len(values), values.shape[1] * values.shape[2]) / np.sqrt(
        values.shape[1] * values.shape[2]
    )


def route(query, support, groups, neighbours):
    """Vote by inverse distance with stable ties in the original anchor order."""
    distances = cdist(query, support)
    nearby = np.argsort(distances, axis=1, kind="stable")[:, :neighbours]
    distances = np.take_along_axis(distances, nearby, axis=1)
    exact = distances == 0
    weights = np.where(exact.any(axis=1, keepdims=True), exact, 1 / np.maximum(distances, 1e-12))
    votes = (weights * (groups[nearby] == 1)).sum(axis=1)
    votes -= (weights * (groups[nearby] == 0)).sum(axis=1)
    return np.where(votes == 0, groups[nearby[:, 0]], votes > 0).astype(int)
