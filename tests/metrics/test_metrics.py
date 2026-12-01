from collections.abc import Sequence
from typing import Literal

import numpy as np
import pytest
import torch

from labcompass.metrics import (
    compute_cell_props,
    compute_e_distance,
    compute_min_max_mse,
    compute_mmd,
    compute_r_squared,
    compute_wasserstein_distance,
)


class TestMetrics:
    @pytest.mark.parametrize("gammas", [None, (0.1, 1.0, 2.0, 5.0, 100.0)])
    @pytest.mark.parametrize("k", [1, 20, 100])
    @pytest.mark.parametrize("n_iter", [10, 20, 50, 100])
    @pytest.mark.parametrize("method", ["exact", "sinkhorn"])
    def test_compute_metrics(
        self,
        gammas: Sequence[float] | None,
        k: int,
        n_iter: int,
        method: Literal["exact", "sinkhorn"]
    ) -> None:

        batch_size = 128
        num_samples = 250
        dim = 10

        pred = torch.linspace(0.1, 1.0, dim).repeat(batch_size, 1)
        target = torch.linspace(0.1, 1.0, dim).repeat(batch_size, 1)*2 + 1

        r2 = compute_r_squared(pred, target)
        e_distance = compute_e_distance(pred, target)
        mmd = compute_mmd(pred, target, gammas=gammas)
        min_mse, max_mse = compute_min_max_mse(pred.unsqueeze(0).repeat(num_samples, 1, 1), target)
        cell_props = compute_cell_props(pred, target, k=k, n_iter=n_iter)
        wasserstein_distance = compute_wasserstein_distance(pred, target, method=method)

        assert -50 < r2 <= 1.0
        assert e_distance >= 0.0
        assert mmd >= 0.0
        assert np.all((0.0 <= cell_props) & (cell_props <= 1.0))
        assert np.all(min_mse >= 0.0)
        assert np.all(max_mse >= 0.0)
        assert wasserstein_distance >= 0.0

    def test_e_distance_detects_spread_difference(self) -> None:
        rng = np.random.default_rng(0)
        n, dim = 800, 5
        base = rng.normal(0.0, 1.0, size=(n, dim))
        same = rng.normal(0.0, 1.0, size=(n, dim))
        wider = rng.normal(0.0, 3.0, size=(n, dim))   # same mean, larger spread

        e_same = compute_e_distance(base, same)
        e_wider = compute_e_distance(base, wider)
        # the energy distance must react to a pure change in spread
        assert e_wider > 10 * abs(e_same)
        # the squared-Euclidean variant only sees the (near-zero) mean shift
        sq_wider = compute_e_distance(base, wider, metric="sqeuclidean")
        mean_shift = 2 * np.sum((base.mean(0) - wider.mean(0)) ** 2)
        assert np.isclose(sq_wider, mean_shift, rtol=0.1, atol=0.1)

    def test_e_distance_zero_for_identical_and_symmetric(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(300, 4))
        y = rng.normal(loc=0.5, size=(250, 4))
        assert np.isclose(compute_e_distance(x, x), 0.0, atol=1e-10)
        assert np.isclose(compute_e_distance(x, y), compute_e_distance(y, x))
        assert compute_e_distance(x, y) > 0.0
        assert compute_e_distance(torch.from_numpy(x), torch.from_numpy(y)) == pytest.approx(compute_e_distance(x, y))

    def test_e_distance_rejects_unknown_metric(self) -> None:
        x = np.zeros((3, 2))
        with pytest.raises(ValueError):
            compute_e_distance(x, x, metric="cosine")
