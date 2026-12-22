from __future__ import annotations

from typing import Any, Dict, List, Optional, cast

import numpy as np
import pytest
from sklearn.metrics import f1_score
from sklearn.utils import check_random_state

from fri.model.base_cvxproblem import Relevance_CVXProblem
from fri.model.base_initmodel import InitModel, LUPI_InitModel
from fri.model.base_lupi import LUPI_Relevance_CVXProblem
from fri.model.base_type import ProblemType
from fri.model.classification import Classification_Relevance_Bound, Classification_SVM
from fri.parameter_searcher import _find_best_model_fast, _fit_candidate
from fri.utils import (
    distance,
    encode_labels_minus_one,
    permutate_feature_in_data,
    r2_score_fast,
    weighted_f1_score,
)


def test_utils_behaviour():
    assert distance([0, 1, 2], [0, 3, 2]) == pytest.approx(2.0)
    rng = check_random_state(0)
    X = np.arange(12, dtype=float).reshape(4, 3)
    X_copy, y = permutate_feature_in_data((X, np.arange(4)), 1, rng)
    assert X_copy.shape == X.shape
    assert np.array_equal(np.sort(X_copy[:, 1]), np.sort(X[:, 1]))
    assert np.array_equal(y, np.arange(4))
    assert np.array_equal(X[:, 1], np.arange(1.0, 13.0, 3.0))

    encoded = encode_labels_minus_one(np.array([2, 5, 2, 5]))
    assert np.array_equal(encoded, np.array([-1, 1, -1, 1]))


def test_weighted_f1_score_branches():
    assert weighted_f1_score([], []) == 0.0
    assert weighted_f1_score(np.empty((2, 0)), np.empty((2, 0))) == 0.0
    assert weighted_f1_score([1, 1, 1], [1, 1, 1]) == 1.0

    y_true = np.array([0, 1, 2, 2])
    y_pred = np.array([0, 2, 2, 1])
    assert weighted_f1_score(y_true, y_pred) == pytest.approx(
        f1_score(y_true, y_pred, average="weighted")
    )

    assert (
        weighted_f1_score(
            np.array([np.nan, np.nan, np.nan]),
            np.array([0, 1, 2]),
        )
        == 0.0
    )


def test_r2_score_fast_zero_variance():
    assert r2_score_fast([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == 1.0
    assert r2_score_fast([1.0, 1.0, 1.0], [2.0, 2.0, 2.0]) == 0.0
    assert r2_score_fast([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


class _DummyBaseInit(InitModel):
    def fit(self, X: Any, y: Any, /, **kwargs: Any) -> Any:
        return super().fit(X, y, **kwargs)

    def predict(self, X: Any) -> Any:
        return super().predict(X)

    def score(self, X: Any, y: Any, **kwargs: Any) -> Any:
        return super().score(X, y, **kwargs)


def test_initmodel_abstract_passthrough_and_errors():
    model = _DummyBaseInit()
    assert model.fit(np.zeros((2, 1)), np.zeros(2)) is None
    assert model.predict(np.zeros((2, 1))) is None
    assert model.score(np.zeros((2, 1)), np.zeros(2)) is None
    with pytest.raises(NotImplementedError):
        _ = model.L1_factor


class _DummyLupiInit(LUPI_InitModel):
    def fit(self, X: Any, y: Any, /, **kwargs: Any) -> Any:
        return self

    def predict(self, X: Any) -> Any:
        return np.zeros(X.shape[0])

    def score(self, X: Any, y: Any, **kwargs: Any) -> Any:
        return 0.0


def test_lupi_initmodel_l1_factor_priv_error():
    model = _DummyLupiInit()
    with pytest.raises(NotImplementedError):
        _ = model.L1_factor_priv


class _DummyProblem(Relevance_CVXProblem):
    def _init_constraints(
        self, parameters: Dict[str, Any], init_model_constraints: Dict[str, float]
    ) -> None:
        return super()._init_constraints(parameters, init_model_constraints)

    def init_objective_UB(self, **kwargs: Any) -> None:
        return super().init_objective_UB(**kwargs)

    def init_objective_LB(self, **kwargs: Any) -> None:
        return super().init_objective_LB(**kwargs)

    def _build_base_lp(self) -> Any:
        return super()._build_base_lp()

    def _solve_request(self, session: Any, meta: Any) -> None:
        return super()._solve_request(session, meta)


def test_cvxproblem_abstract_passthrough_and_helpers():
    X = np.zeros((4, 2))
    y = np.zeros(4)
    problem = _DummyProblem(1, (X, y), {"C": 1.0}, {"loss": 1.0}, probeID=3)
    assert problem.init_objective_UB() is None
    assert problem.init_objective_LB() is None
    assert problem._build_base_lp() is None
    assert problem._solve_request(None, {}) is None

    assert problem.probeID == 3
    assert problem.isProbe
    with pytest.raises(NotImplementedError, match="cvxpy"):
        _ = problem.cvx_problem
    assert problem.accepted_status == ["optimal", "optimal_inaccurate"]
    assert problem.solver_kwargs == {}
    assert problem.objective.value is None
    with pytest.raises(NotImplementedError, match="Custom constraints"):
        problem.add_constraint("c")
    assert problem.constraints == []
    assert problem._retrieve_result() == (1, None)

    text = repr(problem)
    assert "Probe_3" in text
    assert "Lower_1__DummyProblem" in text or "Upper_1__DummyProblem" in text

    assert Relevance_CVXProblem._hashable_value(np.array([1.5, 2.5])) == (1.5, 2.5)
    assert Relevance_CVXProblem._hashable_value(np.float64(1.5)) == 1.5
    assert Relevance_CVXProblem._hashable_value(np.int64(2)) == 2
    assert Relevance_CVXProblem._hashable_value([1, (2, 3)]) == (1, (2, 3))
    assert Relevance_CVXProblem._hashable_value("abc") == "abc"
    assert Relevance_CVXProblem._hashable_value({"a": 1}) == "{'a': 1}"


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def max_linear(self, cache_key, terms):
        self.calls.append((cache_key, terms))
        return self.responses.pop(0)


def test_scalar_bound_helpers_edge_cases():
    failing = cast(Any, _FakeSession([(False, None)]))
    assert _DummyProblem._solve_scalar_lb(failing, "k", 0, 1) == (False, None)

    half_failing = cast(Any, _FakeSession([(True, 1.0), (False, None)]))
    assert _DummyProblem._solve_scalar_lb(half_failing, "k", 0, 1) == (False, None)

    session = _FakeSession([(True, 2.0), (True, -1.0)])
    ok, value = _DummyProblem._solve_scalar_lb(cast(Any, session), "k", 0, 1)
    assert ok
    assert value == pytest.approx(1.0)

    ub_session = _FakeSession([(True, 3.0)])
    ok, value = _DummyProblem._solve_scalar_ub(cast(Any, ub_session), "k", 0, 1, None)
    assert ok
    assert value == pytest.approx(3.0)
    assert ub_session.calls[0][0] == ("scalar_max", "k", 1)

    negative = cast(Any, _FakeSession([(True, -1.0)]))
    assert _DummyProblem._solve_scalar_ub(negative, "k", 0, 1, 1) == (False, None)


def test_cvxproblem_preset_constraints_branches():
    rng = check_random_state(0)
    X = rng.randn(20, 3)
    y = np.where(X[:, 0] > 0, 1.0, -1.0)
    model = Classification_SVM(C=0.8).fit(X, y)
    l1 = model.constraints["w_l1"]
    assert l1 > 0.1

    problem = Classification_Relevance_Bound(
        0,
        (X, y),
        {"C": 0.8},
        model.constraints,
        preset_model={1: [np.nan, np.nan]},
        best_model_state=model.model_state,
    )
    assert problem._active_presets == ()

    positive = Classification_Relevance_Bound(
        0,
        (X, y),
        {"C": 0.8},
        model.constraints,
        preset_model={1: [0.0, 0.1]},
        best_model_state=model.model_state,
    )
    assert positive._active_presets == ((1, 0.0, 0.1),)

    negative = Classification_Relevance_Bound(
        0,
        (X, y),
        {"C": 0.8},
        model.constraints,
        preset_model={1: [-0.05, -0.1]},
        best_model_state=model.model_state,
    )
    assert negative._active_presets == ((1, -0.1, -0.05),)


class _DummyLupiProblem(LUPI_Relevance_CVXProblem):
    def _init_constraints(
        self, parameters: Dict[str, Any], init_model_constraints: Dict[str, float]
    ) -> None:
        pass

    def _build_base_lp(self) -> Any:
        return None

    def _solve_request(self, session: Any, meta: Any) -> None:
        pass

    def _init_objective_LB_LUPI(self, **kwargs: Any) -> None:
        return super()._init_objective_LB_LUPI(**kwargs)

    def _init_objective_UB_LUPI(self, **kwargs: Any) -> None:
        return super()._init_objective_UB_LUPI(**kwargs)


def test_lupi_abstract_objective_passthrough():
    X = np.zeros((4, 3))
    y = np.zeros(4)
    problem = _DummyLupiProblem(
        0,
        (X, y),
        {},
        {},
        best_model_state={"lupi_features": 1},
    )
    assert problem._init_objective_LB_LUPI() is None
    assert problem._init_objective_UB_LUPI() is None


class _AbstractProblemType(ProblemType):
    @classmethod
    def parameters(cls) -> List[str]:
        return super().parameters()

    @classmethod
    def relax_factors(cls) -> List[str]:
        return super().relax_factors()

    @property
    def get_initmodel_template(self) -> Any:
        return super().get_initmodel_template

    @property
    def get_cvxproblem_template(self) -> Any:
        return super().get_cvxproblem_template

    def preprocessing(
        self, data: Any, lupi_features: Optional[int] = None, **kwargs: Any
    ) -> Any:
        return super().preprocessing(data, lupi_features, **kwargs)


class _DummyProblemType(_AbstractProblemType):
    @classmethod
    def parameters(cls) -> List[str]:
        return ["C"]

    @classmethod
    def relax_factors(cls) -> List[str]:
        return ["loss_slack"]


def test_problem_type_defaults_and_errors():
    problem = _DummyProblemType(C=1.0, loss_slack=0.5)
    assert problem.chosen_parameters_ == {"C": 1.0}
    assert problem.get_all_relax_factors() == {"loss_slack": 0.5}
    assert problem.get_initmodel_template is None
    assert problem.get_cvxproblem_template is None
    data = (np.zeros((2, 1)), np.zeros(2))
    assert problem.preprocessing(data) is data
    assert problem.postprocessing("bounds") == "bounds"

    negative = _DummyProblemType(loss_slack=-1.0)
    with pytest.raises(ValueError, match="Slack Factor"):
        negative.get_chosen_relax_factors("loss_slack")

    with pytest.raises(NotImplementedError):
        _AbstractProblemType.parameters()
    with pytest.raises(NotImplementedError):
        _AbstractProblemType.relax_factors()


class _SearchModel(InitModel):
    def __init__(self, C: float = 1.0) -> None:
        super().__init__()
        self.C = C

    def fit(self, X: Any, y: Any = None, /, **kwargs: Any) -> _SearchModel:
        return self

    def predict(self, X: Any) -> Any:
        return np.zeros(len(X))

    def score(self, X: Any, y: Any, **kwargs: Any) -> float:
        raise RuntimeError("score failure")


def test_parameter_searcher_scorer_and_all_nan():
    folds = [
        (
            np.zeros((2, 1)),
            np.zeros(2),
            np.zeros((1, 1)),
            np.zeros(1),
        )
    ]
    scores = _fit_candidate(
        _SearchModel,
        {},
        folds,
        lambda estimator, X, y: 0.75,
        None,
        {"C": 1.0},
    )
    assert scores == [0.75]

    broken = _fit_candidate(
        _SearchModel,
        {},
        folds,
        np.nan,
        None,
        {"C": 1.0},
    )
    assert np.isnan(broken[0])

    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.arange(6, dtype=float)
    best = _find_best_model_fast(
        _SearchModel,
        _SearchModel(),
        {"C": [1.0, 2.0]},
        (X, y),
        np.random.RandomState(0),
        2,
        0,
        None,
        None,
    )
    assert isinstance(best, _SearchModel)
    assert best.C in (1.0, 2.0)
