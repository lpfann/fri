"""Direct-LP equivalence tests against reference values from the cvxpy path."""

import numpy as np
import pytest
from sklearn.utils import check_random_state

from fri.model.classification import (
    Classification_Relevance_Bound,
    Classification_SVM,
)
from fri.model.lupi_classification import (
    LUPI_Classification_Relevance_Bound,
    LUPI_Classification_SVM,
)
from fri.model.lupi_ordinal_regression import (
    LUPI_OrdinalRegression_Relevance_Bound,
    LUPI_OrdinalRegression_SVM,
)
from fri.model.lupi_regression import (
    LUPI_Regression_Relevance_Bound,
    LUPI_Regression_SVM,
)
from fri.model.ordinal_regression import (
    OrdinalRegression_Relevance_Bound,
    OrdinalRegression_SVM,
)
from fri.model.regression import Regression_Relevance_Bound, Regression_SVR


def make_fixture():
    rng = check_random_state(2024)
    n = 30
    X = rng.randn(n, 4)
    w_true = np.array([1.5, -1.0, 0.5, 0.0])
    f = X @ w_true
    y_cls = np.where(f + 0.1 * rng.randn(n) >= 0, 1, -1)
    y_reg = f + 0.1 * rng.randn(n)
    y_ord = np.digitize(f + 0.1 * rng.randn(n), [-0.5, 0.7])

    Xc = X.copy()
    Xl = X[:, :2]
    w_true_l = np.array([1.5, -1.0])
    f_l = Xl @ w_true_l
    y_lcls = np.where(f_l + 0.1 * rng.randn(n) >= 0, 1, -1)
    y_lreg = f_l + 0.1 * rng.randn(n)
    y_lord = np.digitize(f_l + 0.1 * rng.randn(n), [-0.5, 0.7])
    return {
        "X": X,
        "y_cls": y_cls,
        "y_reg": y_reg,
        "y_ord": y_ord,
        "Xc": Xc,
        "y_lcls": y_lcls,
        "y_lreg": y_lreg,
        "y_lord": y_lord,
    }


REFERENCE_CONSTRAINTS = {
    "classification": {"loss": 1.8530084038258823, "w_l1": 3.684738985003881},
    "regression": {"loss": 0.4783606273604734, "w_l1": 2.937444718756318},
    "ordinal": {"loss": 3.9296997142577164, "w_l1": 4.4046658463519845},
    "lupi_classification": {
        "loss": 3.3747930900801157,
        "w_l1": 3.824760406725595,
        "w_priv_l1": 2.109088466360706e-11,
    },
    "lupi_regression": {
        "priv_loss": -1.5774885685963774e-10,
        "scaling_lupi_loss": 1.3,
        "loss": 0.2824797646260772,
        "w_l1": 2.5331737250434756,
        "w_priv_l1": 1.241977304348131e-12,
        "w_priv_pos_l1": 1.230463688931917e-12,
        "w_priv_neg_l1": 1.1513615416213987e-14,
    },
    "lupi_ordinal": {
        "loss": 8.561690850516215e-08,
        "w_l1": 26.256922028682318,
        "w_priv_l1": 2.305092772981006e-09,
    },
}

REFERENCE_BOUNDS = {
    "classification": [
        [0, "L", True, 1.6621829994770336],
        [0, "U", False, None],
        [0, "U", True, 1.6621830194103662],
        [1, "L", True, 1.186342392489748],
        [1, "U", True, 1.1863424552875401],
        [1, "U", False, None],
        [2, "L", True, 0.5992669096191825],
        [2, "U", False, None],
        [2, "U", True, 0.5992669096256696],
        [3, "L", True, 0.23694662037195804],
        [3, "U", True, 0.23694662088366295],
        [3, "U", False, None],
    ],
    "regression": [
        [0, "L", True, 1.454634647018626],
        [0, "U", False, None],
        [0, "U", True, 1.454634655474161],
        [1, "L", True, 0.9963392312368529],
        [1, "U", True, 0.9963392271586909],
        [1, "U", False, None],
        [2, "L", True, 0.475107170626731],
        [2, "U", False, None],
        [2, "U", True, 0.47510716431149497],
        [3, "L", True, 0.011363667597259304],
        [3, "U", False, None],
        [3, "U", True, 0.011363666644057597],
    ],
    "ordinal": [
        [0, "L", True, 2.14674247022805],
        [0, "U", False, None],
        [0, "U", True, 2.146742470249237],
        [1, "L", True, 1.3170807090438232],
        [1, "U", True, 1.317080712490045],
        [1, "U", False, None],
        [2, "L", True, 0.7317080667978516],
        [2, "U", False, None],
        [2, "U", True, 0.7317080701197352],
        [3, "L", True, 0.20913459666487635],
        [3, "U", False, None],
        [3, "U", True, 0.20913459671026477],
    ],
    "lupi_classification": [
        [0, "L", True, 2.433883220608012],
        [0, "U", False, None],
        [0, "U", True, 2.4338832208479797],
        [1, "L", True, 1.3908771861394869],
        [1, "U", True, 1.3908771864009457],
        [1, "U", False, None],
        [2, "L", True, 0.0],
        [2, "U", True, 3.909942977993541e-11],
        [2, "U", True, 4.6450651003910315e-11],
        [3, "L", True, 0.0],
        [3, "U", True, 4.073647026148321e-11],
        [3, "U", True, 4.48931358551305e-11],
    ],
    "lupi_regression": [
        [0, "L", True, 1.4932908288738567],
        [0, "U", False, None],
        [0, "U", True, 1.4932908291137228],
        [1, "L", True, 1.0398828962075493],
        [1, "U", True, 1.0398828961816367],
        [1, "U", False, None],
        [2, "L", True, 2.0302593927472763e-12],
        [2, "U", True, 0.0],
        [2, "U", True, 0.0],
        [2, "U", True, 0.0],
        [2, "U", True, 0.0],
        [3, "L", True, 2.0260438202302846e-12],
        [3, "U", True, 0.0],
        [3, "U", True, 0.0],
        [3, "U", True, 0.0],
        [3, "U", True, 0.0],
    ],
    "lupi_ordinal": [
        [0, "L", True, 14.673612427095755],
        [0, "U", False, None],
        [0, "U", True, 14.673612428733863],
        [1, "L", True, 11.583309601975461],
        [1, "U", True, 11.583309604046503],
        [1, "U", False, None],
        [2, "L", True, 8.249040228003361e-10],
        [2, "L", True, 1.3168379074539221e-09],
        [2, "U", True, 2.471601785231082e-10],
        [2, "U", True, 1.7614056907475235e-10],
        [2, "U", True, 4.823268488739367e-10],
        [2, "U", True, 5.623569796795421e-10],
        [3, "L", True, 1.0561168774346735e-09],
        [3, "L", True, 1.1397703261005958e-09],
        [3, "U", True, 4.767139752471736e-10],
        [3, "U", True, 2.2331408865192227e-10],
        [3, "U", True, 2.565498053161886e-10],
        [3, "U", True, 5.166647802664911e-10],
    ],
}

REFERENCE_PREDICTIONS = {
    "classification": [1, -1],
    "regression": [1.6186311897190933, -1.059037006135123],
    "ordinal": [2, 0],
    "lupi_classification": [1, 1],
    "lupi_regression": [1.7135278860272987, 0.1507282279338909],
    "lupi_ordinal": [2, 1],
}

FIXTURE = make_fixture()


def _check_bounds(problem_cls, data, params, model, name):
    results = []
    for di in range(data[0].shape[1]):
        for p in problem_cls.generate_lower_bound_problem(
            params, model.constraints, model.model_state, data, di, None
        ):
            p.solve()
            results.append(
                [
                    di,
                    "L",
                    bool(p.is_solved),
                    float(p.solved_relevance) if p.is_solved else None,
                ]
            )
        for p in problem_cls.generate_upper_bound_problem(
            params, model.constraints, model.model_state, data, di, None
        ):
            p.solve()
            results.append(
                [
                    di,
                    "U",
                    bool(p.is_solved),
                    float(p.solved_relevance) if p.is_solved else None,
                ]
            )
    expected = REFERENCE_BOUNDS[name]
    assert len(results) == len(expected)
    for got, exp in zip(results, expected):
        assert got[0] == exp[0] and got[1] == exp[1]
        assert got[2] is exp[2], (got, exp)
        if exp[2]:
            assert got[3] == pytest.approx(exp[3], abs=1e-5, rel=1e-4), (got, exp)


def _check_constraints(model, name):
    expected = REFERENCE_CONSTRAINTS[name]
    assert set(model.constraints) == set(expected)
    for key, val in expected.items():
        assert model.constraints[key] == pytest.approx(val, abs=1e-6, rel=1e-5)


def test_classification_baseline_and_bounds():
    X, y = FIXTURE["X"], FIXTURE["y_cls"]
    model = Classification_SVM(C=0.8).fit(X, y)
    _check_constraints(model, "classification")
    assert np.array_equal(model.predict(X)[:2], REFERENCE_PREDICTIONS["classification"])
    _check_bounds(
        Classification_Relevance_Bound,
        (X, y),
        {"C": 0.8},
        model,
        "classification",
    )


def test_regression_baseline_and_bounds():
    X, y = FIXTURE["X"], FIXTURE["y_reg"]
    model = Regression_SVR(C=0.8, epsilon=0.1).fit(X, y)
    _check_constraints(model, "regression")
    assert np.allclose(
        model.predict(X)[:2], REFERENCE_PREDICTIONS["regression"], atol=1e-5
    )
    _check_bounds(
        Regression_Relevance_Bound,
        (X, y),
        {"C": 0.8, "epsilon": 0.1},
        model,
        "regression",
    )


def test_ordinal_baseline_and_bounds():
    X, y = FIXTURE["X"], FIXTURE["y_ord"]
    model = OrdinalRegression_SVM(C=0.8).fit(X, y)
    _check_constraints(model, "ordinal")
    assert np.array_equal(model.predict(X)[:2], REFERENCE_PREDICTIONS["ordinal"])
    _check_bounds(
        OrdinalRegression_Relevance_Bound,
        (X, y),
        {"C": 0.8},
        model,
        "ordinal",
    )


def test_lupi_classification_baseline_and_bounds():
    X, y = FIXTURE["Xc"], FIXTURE["y_lcls"]
    params = {
        "C": 0.8,
        "scaling_lupi_w": 0.7,
        "scaling_lupi_loss": 1.3,
        "lupi_features": 2,
    }
    model = LUPI_Classification_SVM(**params).fit(X, y, lupi_features=2)
    _check_constraints(model, "lupi_classification")
    assert np.array_equal(
        model.predict(X)[:2], REFERENCE_PREDICTIONS["lupi_classification"]
    )
    _check_bounds(
        LUPI_Classification_Relevance_Bound,
        (X, y),
        params,
        model,
        "lupi_classification",
    )


def test_lupi_regression_baseline_and_bounds():
    X, y = FIXTURE["Xc"], FIXTURE["y_lreg"]
    params = {
        "C": 0.8,
        "epsilon": 0.1,
        "scaling_lupi_w": 0.7,
        "scaling_lupi_loss": 1.3,
        "lupi_features": 2,
    }
    model = LUPI_Regression_SVM(**params).fit(X, y, lupi_features=2)
    _check_constraints(model, "lupi_regression")
    assert np.allclose(
        model.predict(X)[:2], REFERENCE_PREDICTIONS["lupi_regression"], atol=1e-5
    )
    _check_bounds(
        LUPI_Regression_Relevance_Bound,
        (X, y),
        params,
        model,
        "lupi_regression",
    )


def test_lupi_ordinal_baseline_and_bounds():
    X, y = FIXTURE["Xc"], FIXTURE["y_lord"]
    params = {"C": 0.8, "scaling_lupi_w": 0.7, "lupi_features": 2}
    model = LUPI_OrdinalRegression_SVM(**params).fit(X, y, lupi_features=2)
    _check_constraints(model, "lupi_ordinal")
    assert np.array_equal(model.predict(X)[:2], REFERENCE_PREDICTIONS["lupi_ordinal"])
    _check_bounds(
        LUPI_OrdinalRegression_Relevance_Bound,
        (X, y),
        params,
        model,
        "lupi_ordinal",
    )


def make_probe_lupi_data(seed, kind):
    rng = np.random.RandomState(seed)
    n, d = 12, 3
    X = rng.randn(n, d)
    signal = X[:, 0] - 0.4 * X[:, 1]
    signal += 0.1 * rng.randn(n)
    if kind == "classification":
        y = np.where(signal >= 0, 1, -1)
    elif kind == "regression":
        y = signal + 0.2 * rng.randn(n)
    else:
        y = np.digitize(signal, [-0.5, 0.5])
    X_priv = rng.randn(n, 2)
    return np.hstack([X, X_priv]), y


def test_lupi_baselines_extreme_scaling_reference_optima():
    Xc, y_cls = make_probe_lupi_data(108, "classification")
    model_cls = LUPI_Classification_SVM(
        C=1e6,
        scaling_lupi_w=1e6,
        scaling_lupi_loss=1e6,
        lupi_features=2,
    ).fit(Xc, y_cls, lupi_features=2)
    obj_cls = 1e6 * model_cls.constraints["loss"] + 0.5 * (
        model_cls.constraints["w_l1"] + 1e6 * model_cls.constraints["w_priv_l1"]
    )
    assert obj_cls == pytest.approx(1.7046685822484318, rel=1e-4)

    Xc, y_reg = make_probe_lupi_data(110, "regression")
    model_reg = LUPI_Regression_SVM(
        C=1e6,
        epsilon=0.0,
        scaling_lupi_w=1e6,
        scaling_lupi_loss=1e6,
        lupi_features=2,
    ).fit(Xc, y_reg, lupi_features=2)
    obj_reg = (
        1e6 * model_reg.constraints["loss"]
        + 0.5 * model_reg.constraints["w_l1"]
        + 0.25
        * 1e6
        * (
            model_reg.constraints["w_priv_pos_l1"]
            + model_reg.constraints["w_priv_neg_l1"]
        )
    )
    assert obj_reg == pytest.approx(1647738.6760520467, rel=1e-4)

    Xc, y_ord = make_probe_lupi_data(112, "ordinal")
    model_ord = LUPI_OrdinalRegression_SVM(
        C=1e6, scaling_lupi_w=1e6, lupi_features=2
    ).fit(Xc, y_ord, lupi_features=2)
    obj_ord = 1e6 * model_ord.constraints["loss"] + 0.5 * (
        model_ord.constraints["w_l1"] + 1e6 * model_ord.constraints["w_priv_l1"]
    )
    assert obj_ord == pytest.approx(5.948648155678565, rel=1e-4)


def test_session_cache_invalidated_by_in_place_data_mutation():
    from fri.fastlp import clear_cache

    clear_cache()
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([-1, -1, 1, 1])
    args = ({"C": 1.0}, {"loss": 0.0, "w_l1": 1.0}, None)

    def solve_lb():
        problem = Classification_Relevance_Bound(0, (X, y), *args)
        problem.init_objective_LB()
        problem.isLowerBound = True
        problem.solve()
        assert problem.is_solved
        return problem.solved_relevance

    before = solve_lb()
    X *= 2.0
    after_mutation = solve_lb()
    clear_cache()
    after_clear = solve_lb()
    assert after_mutation == pytest.approx(after_clear)
    assert after_mutation != pytest.approx(before)
    clear_cache()


def test_infeasible_bound_reported_unsolved():
    X, y = FIXTURE["X"], FIXTURE["y_cls"]
    # Impossible L1 budget: the base LP has no feasible point.
    problem = Classification_Relevance_Bound(
        0,
        (X, y),
        {"C": 1.0},
        {"loss": 100.0, "w_l1": -1.0},
        None,
        {"w": np.zeros(X.shape[1]), "b": 0.0},
    )
    problem.init_objective_LB()
    problem.isLowerBound = True
    problem.solve()
    assert not problem.is_solved
    # solved_relevance raises a plain Exception.
    with pytest.raises(Exception):  # noqa: B017
        _ = problem.solved_relevance
