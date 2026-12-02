"""SELO query-local Gaussian kernel ridge regression for a calibrated floor."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from .encoder import validate_radio
from .routing import fingerprints, partition, route


def kernel_width(squared_distances):
    """Lower median of all off-diagonal squared distances, with a positive floor."""
    off = squared_distances[~np.eye(len(squared_distances), dtype=bool)]
    if not len(off):
        return 1e-4
    middle = (len(off) - 1) // 2
    return max(float(np.partition(off, middle)[middle]), 1e-4)


def mass_ranks(cumulative, tau):
    """Return one-based prefix lengths; tau=1 keeps all anchors even after underflow."""
    if not 0 < tau <= 1:
        raise ValueError("tau must belong to (0, 1]")
    if tau == 1:
        return np.full(len(cumulative), cumulative.shape[1], dtype=int)
    return 1 + np.count_nonzero(cumulative[:, :-1] < tau, axis=1)


def mass_profiles(distances):
    order = np.argsort(distances, axis=1, kind="stable")
    sorted_distances = np.take_along_axis(distances, order, axis=1)
    # The shift cancels in the normalization and avoids a zero denominator.
    mass = np.cumsum(np.exp(-(sorted_distances - sorted_distances[:, :1])), axis=1)
    return order, sorted_distances, mass / mass[:, -1:]


class Region:
    """Cache a region's Gaussian Gram matrix and coefficients by selected index set."""

    def __init__(self, embedding, xy, ridge):
        square = cdist(embedding, embedding, "sqeuclidean")
        self.width = kernel_width(square)
        self.embedding = embedding
        self.center = xy.mean(axis=0)
        # The paper's divide/multiply by 20 m cancels in this linear solve.
        self.offset = xy - self.center
        self.gram = np.exp(-square / self.width)
        self.ridge = ridge
        self._coefficients = {}

    def distances(self, embedding):
        return cdist(embedding, self.embedding, "sqeuclidean") / self.width

    def predict(self, embedding, tau):
        distances = self.distances(embedding)
        _, ordered, cumulative = mass_profiles(distances)
        rank = mass_ranks(cumulative, tau)
        cutoff = ordered[np.arange(len(distances)), rank - 1, None]
        selected = distances <= cutoff
        subsets, membership = np.unique(selected, axis=0, return_inverse=True)
        prediction = np.empty((len(embedding), 2))
        for j, subset in enumerate(subsets):
            key = subset.tobytes()
            indices = np.flatnonzero(subset)
            if key not in self._coefficients:
                matrix = self.gram[np.ix_(indices, indices)] + self.ridge * np.eye(len(indices))
                self._coefficients[key] = cho_solve(cho_factor(matrix, lower=True), self.offset[indices])
            rows = np.flatnonzero(membership.reshape(-1) == j)
            kernel = np.exp(-distances[np.ix_(rows, indices)])
            prediction[rows] = self.center + kernel @ self._coefficients[key]
        return prediction


class Localizer:
    """Fit one floor from labeled anchors, then predict points in the same AP order."""

    def __init__(self, encoder, support_x, support_mask, support_xy, ap_ids,
                 *, tau, neighbours=1, ridge=0.005):
        x, mask, ap_ids = validate_radio(support_x, support_mask, ap_ids)
        xy = np.asarray(support_xy, dtype=np.float64)
        if len(x) == 0 or xy.shape != (len(x), 2) or not np.isfinite(xy).all():
            raise ValueError("Provide a nonempty set of anchors with finite (x, y) coordinates")
        if not 0 < tau <= 1 or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("Expected tau in (0, 1] and a positive finite ridge")
        if not isinstance(neighbours, int) or neighbours < 1:
            raise ValueError("neighbours must be a positive integer")
        self.encoder = encoder
        self.tau = tau
        self.neighbours = neighbours
        self.ap_ids = ap_ids.copy()
        self.groups = partition(xy)
        self.support_fingerprints = fingerprints(x, mask)
        embedding = encoder.encode(x, mask)
        self.regions = {
            int(g): Region(embedding[self.groups == g], xy[self.groups == g], ridge)
            for g in np.unique(self.groups)
        }

    def assign(self, x, mask):
        if len(self.regions) == 1:
            return np.zeros(len(x), dtype=int)
        return route(fingerprints(x, mask), self.support_fingerprints, self.groups, self.neighbours)

    def predict(self, query_x, query_mask, ap_ids):
        x, mask, ap_ids = validate_radio(query_x, query_mask, ap_ids)
        if not np.array_equal(ap_ids, self.ap_ids):
            raise ValueError("Query AP IDs must match the registered support AP order")
        prediction = np.empty((len(x), 2))
        # Batches are only for memory use. Each query is routed and decoded independently.
        for start in range(0, len(x), 256):
            sl = slice(start, start + 256)
            groups = self.assign(x[sl], mask[sl])
            embedding = self.encoder.encode(x[sl], mask[sl])
            for g, region in self.regions.items():
                rows = np.flatnonzero(groups == g)
                if len(rows):
                    prediction[start + rows] = region.predict(embedding[rows], self.tau)
        return prediction
