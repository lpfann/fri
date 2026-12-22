from __future__ import annotations

import importlib

import numpy as np
import pytest
from sklearn.utils import check_random_state

from fri.fastlp import LPResult
from fri.model.base_cvxproblem import Relevance_CVXProblem
from fri.model.classification import (
    Classification_Relevance_Bound,
    Classification_SVM,
)
from fri.model.lupi_classification import (
    LUPI_Classification,
    LUPI_Classification_SVM,
)
from fri.model.lupi_ordinal_regression import (
    LUPI_OrdinalRegression,
    LUPI_OrdinalRegression_Relevance_Bound,
    LUPI_OrdinalRegression_SVM,
)
from fri.model.lupi_regression import (
    LUPI_Regression,
    LUPI_Regression_Relevance_Bound,
    LUPI_Regression_SVM,
)
from fri.model.ordinal_regression import (
    OrdinalRegression,
    OrdinalRegression_Relevance_Bound,
    OrdinalRegression_SVM,
    ordinal_scores,
)
from fri.model.regression import Regression_SVR


def _data():
    rng = check_random_state(42)
    n = 24
    X = rng.randn(n, 3)
    X_priv = rng.randn(n, 2)
    y_cls = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    y_reg = np.linspace(-1.0, 1.0, n)
    y_ord = (np.arange(n) % 3).astype(float)
    return {
        "X": X,
        "Xc": np.hstack([X, X_priv]),
        "y_cls": y_cls,
        "y_reg": y_reg,
        "y_ord": y_ord,
    }


DATA = _data()


@pytest.mark.parametrize(
    ("module_path", "cls_name", "key", "fit_kwargs"),
    [
        ("fri.model.classification", "Classification_SVM", "y_cls", {}),
        ("fri.model.regression", "Regression_SVR", "y_reg", {}),
        ("fri.model.ordinal_regression", "OrdinalRegression_SVM", "y_ord", {}),
        (
            "fri.model.lupi_classification",
            "LUPI_Classification_SVM",
            "y_cls",
            {"lupi_features": 2},
        ),
        (
            "fri.model.lupi_regression",
            "LUPI_Regression_SVM",
            "y_reg",
            {"lupi_features": 2},
        ),
        (
            "fri.model.lupi_ordinal_regression",
            "LUPI_OrdinalRegression_SVM",
            "y_ord",
            {"lupi_features": 2},
        ),
    ],
)
def test_baseline_lp_failure_paths(monkeypatch, module_path, cls_name, key, fit_kwargs):
    module = importlib.import_module(module_path)
    monkeypatch.setattr(
        module,
        "solve_cached_model",
        lambda *args, **kwargs: LPResult(False, "infeasible"),
    )
    model_cls = getattr(module, cls_name)
    X = DATA["Xc"] if fit_kwargs.get("lupi_features") else DATA["X"]
    with pytest.raises(ValueError, match="Baseline"):
        model_cls().fit(X, DATA[key], **fit_kwargs)


@pytest.mark.parametrize(
    "problem_cls",
    [LUPI_Classification, LUPI_Regression, LUPI_OrdinalRegression],
)
def test_lupi_problem_preprocessing_errors(problem_cls):
    problem = problem_cls()
    assert problem.lupi_features is None
    X = DATA["X"]
    y = DATA["y_cls"]
    with pytest.raises(ValueError, match="missing"):
        problem.preprocessing((X, y), lupi_features=None)
    with pytest.raises(ValueError, match="not type int"):
        problem.preprocessing((X, y), lupi_features=1.0)
    with pytest.raises(ValueError, match="looks wrong"):
        problem.preprocessing((X, y), lupi_features=0)


def test_lupi_classification_preprocessing_multiclass_error():
    X = DATA["X"]
    y = (np.arange(X.shape[0]) % 3).astype(float)
    with pytest.raises(ValueError, match="Only binary"):
        LUPI_Classification().preprocessing((X, y), lupi_features=1)


def test_ordinal_preprocessing_shifts_labels():
    X = DATA["X"]
    shifted = DATA["y_ord"] + 5.0
    _, y_out = OrdinalRegression().preprocessing((X, shifted))
    assert np.min(y_out) == 0.0

    problem = LUPI_OrdinalRegression()
    _, y_out = problem.preprocessing((DATA["Xc"], shifted), lupi_features=2)
    assert np.min(y_out) == 0.0


@pytest.mark.parametrize(
    ("model_cls", "key"),
    [
        (LUPI_Classification_SVM, "y_cls"),
        (LUPI_Regression_SVM, "y_reg"),
        (LUPI_OrdinalRegression_SVM, "y_ord"),
    ],
)
def test_lupi_fit_lupi_features_argument_paths(model_cls, key):
    Xc = DATA["Xc"]
    y = DATA[key]

    model = model_cls(lupi_features=None)
    with pytest.raises(ValueError, match="No amount"):
        model.fit(Xc, y)

    model_missing_attr = model_cls(lupi_features=None)
    del model_missing_attr.lupi_features
    with pytest.raises(ValueError, match="No amount"):
        model_missing_attr.fit(Xc, y)

    model_arg = model_cls(lupi_features=None)
    fitted = model_arg.fit(Xc, y, lupi_features=2)
    assert fitted.lupi_features == 2


def test_classification_score_verbose():
    X = DATA["X"]
    y = DATA["y_cls"]
    model = Classification_SVM(C=0.8).fit(X, y)
    report = model.score(X, y, verbose=1)
    assert isinstance(report, str)
    assert "precision" in report


def test_lupi_classification_score_verbose():
    Xc = DATA["Xc"]
    y = DATA["y_cls"]
    model = LUPI_Classification_SVM(
        C=0.8,
        scaling_lupi_w=0.7,
        scaling_lupi_loss=1.3,
        lupi_features=2,
    ).fit(Xc, y, lupi_features=2)
    report = model.score(Xc, y, verbose=1)
    assert isinstance(report, str)
    assert "precision" in report


def test_ordinal_scores_edge_paths():
    single = np.array([0, 0])
    assert ordinal_scores(single, single, error_type="mae", return_error=True) == 0.0
    y = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="not available"):
        ordinal_scores(y, y, error_type="bad")
    assert ordinal_scores(y, y, error_type="mae", return_error=True) == 0.0


def test_ordinal_relevance_bound_missing_bins():
    X = DATA["X"]
    n = X.shape[0]
    y_gaps = np.array([0, 2, 3] * (n // 3))
    model = OrdinalRegression_SVM(C=0.8).fit(X, y_gaps)
    problem = OrdinalRegression_Relevance_Bound(
        0,
        (X, y_gaps),
        {"C": 0.8},
        model.constraints,
        None,
        model.model_state,
    )
    lp_model, _ = problem._build_base_lp()
    assert lp_model.ncol > 0

    y_shifted = np.array([2, 3] * (n // 2))
    problem_shifted = OrdinalRegression_Relevance_Bound(
        0,
        (X, y_shifted),
        {"C": 0.8},
        model.constraints,
        None,
        model.model_state,
    )
    lp_shifted, _ = problem_shifted._build_base_lp()
    assert lp_shifted.ncol > 0
    assert lp_shifted.nrow > 0


def test_lupi_ordinal_private_bound_cache_hit():
    Xc = DATA["Xc"]
    y = DATA["y_ord"]
    params = {"C": 0.8, "scaling_lupi_w": 0.7}
    model = LUPI_OrdinalRegression_SVM(lupi_features=2, **params).fit(
        Xc, y, lupi_features=2
    )
    private_index = Xc.shape[1] - 2
    problems = list(
        LUPI_OrdinalRegression_Relevance_Bound.generate_lower_bound_problem(
            params,
            model.constraints,
            model.model_state,
            (Xc, y),
            private_index,
            None,
        )
    )
    assert len(problems) == 2
    problem = problems[0]
    assert problem.solve() is problem
    first_solved = problem.is_solved
    first_value = problem._solved_relevance
    problem.solve()
    assert problem.is_solved is first_solved
    assert problem._solved_relevance == first_value


def test_lupi_regression_private_bound_cache_hit():
    Xc = DATA["Xc"]
    y = DATA["y_reg"]
    params = {
        "C": 0.8,
        "epsilon": 0.1,
        "scaling_lupi_w": 0.7,
        "scaling_lupi_loss": 1.3,
    }
    model = LUPI_Regression_SVM(lupi_features=2, **params).fit(Xc, y, lupi_features=2)
    private_index = Xc.shape[1] - 2
    problem = next(
        iter(
            LUPI_Regression_Relevance_Bound.generate_lower_bound_problem(
                params,
                model.constraints,
                model.model_state,
                (Xc, y),
                private_index,
                None,
            )
        )
    )
    assert problem.solve() is problem
    first_solved = problem.is_solved
    first_value = problem._solved_relevance
    problem.solve()
    assert problem.is_solved is first_solved
    assert problem._solved_relevance == first_value


def test_regression_svr_baseline_failure_direct(monkeypatch):
    import fri.model.regression as regression_module

    monkeypatch.setattr(
        regression_module,
        "solve_cached_model",
        lambda *args, **kwargs: LPResult(False, "infeasible"),
    )
    with pytest.raises(ValueError, match="Baseline"):
        Regression_SVR().fit(DATA["X"], DATA["y_reg"])


def test_cvxproblem_dummy_direct_instantiation():
    X = DATA["X"]
    y = DATA["y_cls"]
    problem = Classification_Relevance_Bound(
        0,
        (X, y),
        {"C": 0.8},
        {"loss": 1.0, "w_l1": 1.0},
    )
    assert isinstance(problem, Relevance_CVXProblem)
