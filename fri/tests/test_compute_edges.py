from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from sklearn.utils import check_random_state

from fri.compute import (
    RelevanceBoundsIntervals,
    create_probe_statistic,
)
from fri.model.classification import Classification, Classification_SVM
from fri.model.lupi_classification import LUPI_Classification, LUPI_Classification_SVM


@pytest.fixture(scope="module")
def normal_computer():
    rng = check_random_state(7)
    X = rng.randn(30, 4)
    y = np.where(X[:, 0] > 0, 1.0, -1.0)
    model = Classification_SVM(C=0.8).fit(X, y)
    computer = RelevanceBoundsIntervals(
        (X, y),
        Classification(),
        model,
        np.random.RandomState(0),
        n_resampling=2,
        n_jobs=1,
        verbose=0,
    )
    return computer


def test_compute_without_explicit_parallel(normal_computer):
    dims = np.arange(4)
    intervals = normal_computer.compute_relevance_bounds(dims)
    assert intervals.shape == (4, 2)
    probe_values = normal_computer.compute_probe_values(dims, isUpper=True)
    assert probe_values.ndim == 1


def test_create_interval_infeasible_error(normal_computer):
    with pytest.raises(Exception, match="Infeasible"):
        normal_computer._create_interval(0, {0: []})


def test_add_sign_to_preset_infeasible(normal_computer, capsys):
    w = normal_computer.best_init_model.model_state["w"]
    feature = int(np.argmax(np.abs(w)))
    l1 = normal_computer.init_constraints["w_l1"]
    value = float(np.sign(w[feature]) * (abs(l1) + 1.0))
    result = normal_computer._add_sign_to_preset({feature: np.array([value])})
    assert result is None
    out = capsys.readouterr().out
    assert "Presets are not feasible" in out


def test_grouping_requires_fitted_model():
    computer = object.__new__(RelevanceBoundsIntervals)
    cast(Any, computer).best_init_model = None
    with pytest.raises(Exception, match="Model needs to be fitted"):
        computer.grouping(np.zeros((1, 2)))


def test_create_probe_statistic_zero_probes_verbose():
    stat = create_probe_statistic([], 1e-4, verbose=1)
    assert stat.n_probes == 0
    assert stat.lower_threshold == 0
    assert stat.upper_threshold == 0


def test_multi_preset_with_lupi_features():
    rng = check_random_state(11)
    X = rng.randn(24, 3)
    X_priv = rng.randn(24, 2)
    Xc = np.hstack([X, X_priv])
    y = np.where(np.arange(Xc.shape[0]) % 2 == 0, 1.0, -1.0)
    problem_type = LUPI_Classification(loss_slack=0.5)
    data = problem_type.preprocessing((Xc, y), lupi_features=2)
    model = LUPI_Classification_SVM(
        C=0.8,
        scaling_lupi_w=0.7,
        scaling_lupi_loss=1.3,
        lupi_features=2,
    ).fit(Xc, y, lupi_features=2)
    computer = RelevanceBoundsIntervals(
        data,
        problem_type,
        model,
        np.random.RandomState(0),
        n_resampling=1,
        n_jobs=1,
        verbose=0,
    )
    unconstrained, _ = computer.get_normalized_lupi_intervals(2)
    ranges = computer.compute_multi_preset_relevance_bounds({0: 0.0}, lupi_features=2)
    assert ranges.shape == (Xc.shape[1], 2)
    assert np.all(np.isfinite(ranges))
    assert ranges[0] == pytest.approx([0.0, 0.0])
    assert not np.allclose(ranges, unconstrained)
    assert ranges[0, 1] < unconstrained[0, 1]

    with pytest.raises(ValueError, match="non-privileged"):
        computer.compute_multi_preset_relevance_bounds({3: 0.0}, lupi_features=2)


def test_create_interval_fixed_scalar_and_vector(normal_computer):
    assert normal_computer._create_interval(0, {}, {0: 0.5}) == pytest.approx(
        [0.5, 0.5]
    )
    assert normal_computer._create_interval(
        0, {}, {0: np.array([0.1, 0.2])}
    ) == pytest.approx([0.1, 0.2])
