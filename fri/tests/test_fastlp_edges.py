from __future__ import annotations

import numpy as np
import pytest

from fri import fastlp
from fri.fastlp import (
    LPBuilder,
    LPModel,
    LPResult,
    RelevanceSession,
    add_preset_rows,
    baseline_key,
    build_lp_with_presets,
    clear_cache,
    get_relevance_session,
    solve_cached_model,
    solve_model,
)


def _simple_model(cost=1.0):
    builder = LPBuilder()
    x = builder.add_vars(1, lb=0.0, ub=10.0, cost=cost)
    row = builder.add_rows(1, lower=0.0, upper=10.0)[0]
    builder.add_entries(row, x[0], 1.0)
    return builder.build()


class _DummyData:
    pass


def test_lp_builder_empty_inputs():
    builder = LPBuilder()
    assert builder.add_vars(0).size == 0
    assert builder.add_rows(0).size == 0
    builder.add_entries([], [], [])
    builder.add_dense([], np.empty((0, 0)), [])
    builder.add_dense([0], np.empty((1, 0)), [])
    builder.add_dense([0], np.empty((0, 1)), [])
    builder.add_vars(2, lb=0.0, ub=1.0, cost=[1.0, 2.0])
    builder.add_rows(1, lower=0.0, upper=1.0)
    model = builder.build()
    assert model.ncol == 2
    assert model.nrow == 1
    assert model.a_matrix.nnz == 0


def test_highs_solver_validation_and_basis_fallback():
    model = _simple_model()
    solver = fastlp.HighsSolver(model)
    with pytest.raises(ValueError, match="Objective"):
        solver.set_cost(np.zeros(2))
    with pytest.raises(ValueError, match="Column bound"):
        solver.set_col_bounds(np.zeros(2))
    with pytest.raises(ValueError, match="Row bound"):
        solver.set_row_bounds(np.zeros(2))
    assert solver.solve(cost=np.array([1.0]), basis=object())
    assert solver.result().optimal
    assert solver.get_basis() is not None


def test_solve_model_cost_scaling_extremes():
    result_high = solve_model(_simple_model(cost=2e4))
    assert result_high.optimal
    assert result_high.objective == pytest.approx(0.0)
    assert result_high.row_dual is not None

    builder = LPBuilder()
    builder.add_vars(1, lb=1.0, ub=2.0, cost=2e4)
    result_high = solve_model(builder.build())
    assert result_high.optimal
    assert result_high.objective == pytest.approx(2e4)
    assert result_high.row_dual is not None

    builder = LPBuilder()
    builder.add_vars(1, lb=1.0, ub=2.0, cost=1e-5)
    result_low = solve_model(builder.build())
    assert result_low.optimal
    assert result_low.objective == pytest.approx(1e-5)


def test_solve_cached_model_cost_scaling():
    clear_cache()
    builder = LPBuilder()
    builder.add_vars(1, lb=1.0, ub=2.0, cost=2e4)
    model = builder.build()
    result = solve_cached_model(
        "scaled-key",
        lambda: model,
        model.cost,
        model.col_lower,
        model.col_upper,
        model.row_lower,
        model.row_upper,
    )
    assert result.optimal
    assert result.objective == pytest.approx(2e4)
    clear_cache()


def test_baseline_key_object_dtype():
    arr = np.array([1, "a"], dtype=object)
    first = baseline_key("model", arr, extra=("x", 1))
    second = baseline_key("model", arr, extra=("x", 1))
    assert first == second
    assert isinstance(first, bytes)


def test_baseline_solver_cache_eviction():
    clear_cache()
    model = _simple_model()
    builder = lambda: model  # noqa: E731
    total = fastlp._MAX_CACHED_BASELINE_SOLVERS + 2
    for i in range(total):
        result = solve_cached_model(
            ("evict", i),
            builder,
            model.cost,
            model.col_lower,
            model.col_upper,
            model.row_lower,
            model.row_upper,
        )
        assert result.optimal
    assert len(fastlp._BASELINE_SOLVERS) == fastlp._MAX_CACHED_BASELINE_SOLVERS
    clear_cache()


def test_remember_basis_eviction_and_none():
    clear_cache()
    model = _simple_model()
    session = RelevanceSession(model, {}, "struct-basis", True)
    session._remember_basis(None)
    assert "struct-basis" not in fastlp._PRIMARY_BASIS

    for i in range(515):
        session._remember_basis(object(), request_key=i)
    bases = fastlp._PRIMARY_BASIS_BY_KEY["struct-basis"]
    assert len(bases) == 512
    assert 0 not in bases
    assert 514 in bases

    for i in range(fastlp._MAX_CACHED_BASES + 2):
        session.structural_key = f"struct-{i}"
        session._remember_basis(object())
    assert len(fastlp._PRIMARY_BASIS) == fastlp._MAX_CACHED_BASES
    assert set(fastlp._PRIMARY_BASIS_BY_KEY) <= set(fastlp._PRIMARY_BASIS)
    clear_cache()


def test_relevance_session_cache_helpers():
    model = _simple_model()
    session = RelevanceSession(model, {}, "struct-cache", True)
    assert session.get_cached("missing") is None
    sentinel = object()
    assert session.store_cached("key", sentinel) is sentinel
    assert session.get_cached("key") is sentinel


def test_get_relevance_session_non_weakrefable_and_cache_eviction():
    clear_cache()
    model = _simple_model()
    key = ("session", "nonweak")
    session = get_relevance_session(
        key,
        ("struct", "nonweak"),
        lambda: (model, {"meta": 1}),
        [1, 2, 3],
    )
    assert session is not None
    assert fastlp._SESSION_CACHE[key][0] is None
    clear_cache()

    refs = [_DummyData() for _ in range(fastlp._MAX_CACHED_SESSIONS + 2)]
    total = len(refs)
    structural = ("struct-evict",)
    for i in range(total):
        skey = ("session-evict", i)
        skey_struct = structural if i < 2 else ("struct-evict", i)
        get_relevance_session(
            skey,
            skey_struct,
            lambda: (model, {}),
            refs[i],
        )
    assert len(fastlp._SESSION_CACHE) == fastlp._MAX_CACHED_SESSIONS
    assert ("session-evict", 0) not in fastlp._SESSION_CACHE
    assert ("session-evict", 1) not in fastlp._SESSION_CACHE
    assert structural not in fastlp._PRIMARY_SESSION
    clear_cache()


def test_add_preset_rows_and_build_lp_with_presets():
    builder = LPBuilder()
    w_pos = builder.add_vars(2, lb=0.0, ub=2.0)
    w_neg = builder.add_vars(2, lb=0.0, ub=2.0)
    add_preset_rows(
        builder,
        [(0, -0.5, 1.5), (1, -1.0, 0.5)],
        w_pos,
        w_neg,
    )
    model = builder.build()
    assert model.nrow == 4
    assert model.a_matrix.nnz == 8

    base = build_lp_with_presets(
        ncol=4,
        nrow=1,
        cost=[0.0, 0.0, 0.0, 0.0],
        col_lower=[0.0, 0.0, 0.0, 0.0],
        col_upper=[1.0, 1.0, 1.0, 1.0],
        row_lower=[0.0],
        row_upper=[1.0],
        indptr=[0, 1, 1, 1, 1],
        indices=[0],
        values=[1.0],
        active_presets=[],
        w_pos=w_pos,
        w_neg=w_neg,
    )
    assert base.nrow == 1

    with_presets = build_lp_with_presets(
        ncol=4,
        nrow=1,
        cost=[0.0, 0.0, 0.0, 0.0],
        col_lower=[0.0, 0.0, 0.0, 0.0],
        col_upper=[1.0, 1.0, 1.0, 1.0],
        row_lower=[0.0],
        row_upper=[1.0],
        indptr=[0, 1, 1, 1, 1],
        indices=[0],
        values=[1.0],
        active_presets=[(1, -0.5, 0.75)],
        w_pos=np.array([0, 1]),
        w_neg=np.array([2, 3]),
    )
    assert with_presets.nrow == 3
    assert with_presets.row_lower[1] == pytest.approx(-0.5)
    assert with_presets.row_upper[1] == pytest.approx(np.inf)
    assert with_presets.row_lower[2] == pytest.approx(-np.inf)
    assert with_presets.row_upper[2] == pytest.approx(0.75)


def test_lp_result_unsolved():
    result = LPResult(False, "infeasible")
    assert not result.optimal
    assert result.objective is None
    assert result.x is None
    assert result.row_dual is None
    assert isinstance(_simple_model(), LPModel)


def test_released_highs_solver_raises():
    solver = fastlp.HighsSolver(_simple_model())
    highs = solver.detach_highs()
    assert highs is not None
    with pytest.raises(RuntimeError, match="released"):
        solver.solve()
    fastlp._release_highs(highs)


def test_zero_column_infeasible_lp_result():
    builder = LPBuilder()
    builder.add_rows(1, lower=1.0, upper=2.0)
    model = builder.build()
    result = solve_model(model)
    assert not result.optimal
    assert result.objective is None


def test_recycled_basis_nonterminal_status_retries_cold():
    status = fastlp.highspy.HighsModelStatus

    class _FakeHighs:
        def __init__(self, statuses):
            self.statuses = list(statuses)
            self.clears = 0
            self.runs = 0

        def run(self):
            self.runs += 1
            if self.statuses:
                self.status = self.statuses.pop(0)

        def getModelStatus(self):
            return self.status

        def clearSolver(self):
            self.clears += 1

        def getObjectiveValue(self):
            return 7.0

    model = _simple_model()
    solver = fastlp.HighsSolver(model)
    fake = _FakeHighs([status.kUnknown, status.kOptimal])
    solver.highs = fake
    solver._has_basis = True
    assert solver.solve()
    assert solver.objective == pytest.approx(7.0)
    assert fake.clears == 1
    assert fake.runs == 2

    cold = fastlp.HighsSolver(model)
    fake_cold = _FakeHighs([status.kUnknown])
    cold.highs = fake_cold
    cold._has_basis = False
    assert not cold.solve()
    assert fake_cold.clears == 0
    assert fake_cold.runs == 1


def test_relevance_session_close_and_reopen():
    clear_cache()
    model = _simple_model()
    session = RelevanceSession(model, {}, "struct-reopen", True)
    assert session.max_linear("k1", [(0, 1.0)]) == (True, pytest.approx(10.0))
    session.close()
    assert session.solver.highs is None
    assert session.max_linear("k2", [(0, 1.0)]) == (True, pytest.approx(10.0))
    assert session.solver.highs is not None
    session.close()
    clear_cache()


def test_concurrent_baseline_solves_are_atomic(monkeypatch):
    import threading

    clear_cache()
    fastlp.clear_cache()
    builder = LPBuilder()
    builder.add_vars(1, lb=1.0, ub=2.0, cost=0.0)
    model = builder.build()
    solve_lock = threading.Lock()
    result_barrier = threading.Barrier(2)
    original_solve = fastlp.HighsSolver.solve
    original_result = fastlp.HighsSolver.result

    def locked_solve(self, *args, **kwargs):
        with solve_lock:
            return original_solve(self, *args, **kwargs)

    def synchronized_result(self):
        result_barrier.wait(timeout=1.0)
        return original_result(self)

    monkeypatch.setattr(fastlp.HighsSolver, "solve", locked_solve)
    monkeypatch.setattr(fastlp.HighsSolver, "result", synchronized_result)
    start_barrier = threading.Barrier(2)
    observed = {}

    def worker(name, cost):
        start_barrier.wait()
        result = solve_cached_model(
            "shared-key",
            lambda: model,
            np.array([cost]),
            model.col_lower,
            model.col_upper,
            model.row_lower,
            model.row_upper,
        )
        observed[name] = (cost, result.objective)

    threads = [
        threading.Thread(target=worker, args=("a", 1.0)),
        threading.Thread(target=worker, args=("b", 2.0)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert observed == {"a": (1.0, pytest.approx(1.0)), "b": (2.0, pytest.approx(2.0))}
    clear_cache()


def test_concurrent_relevance_session_solves_are_atomic(monkeypatch):
    import threading

    clear_cache()
    builder = LPBuilder()
    builder.add_vars(1, lb=1.0, ub=2.0, cost=0.0)
    model = builder.build()
    session = RelevanceSession(model, {}, "struct-thread", True)
    solve_lock = threading.Lock()
    solve_barrier = threading.Barrier(2, timeout=1.0)
    original_solve = fastlp.HighsSolver.solve

    def synchronized_solve(self, *args, **kwargs):
        with solve_lock:
            result = original_solve(self, *args, **kwargs)
        solve_barrier.wait()
        return result

    monkeypatch.setattr(fastlp.HighsSolver, "solve", synchronized_solve)
    start_barrier = threading.Barrier(2)
    observed = {}

    def worker(coef):
        start_barrier.wait()
        observed[coef] = session.max_linear(("thread", coef), [(0, float(coef))])

    threads = [
        threading.Thread(target=worker, args=(1,)),
        threading.Thread(target=worker, args=(2,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert observed[1][0] and observed[1][1] == pytest.approx(2.0)
    assert observed[2][0] and observed[2][1] == pytest.approx(4.0)
    session.close()
    clear_cache()
