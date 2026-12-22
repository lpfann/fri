"""Small direct-LP layer on top of HiGHS.

The original implementation built one cvxpy problem per LP solve.  For the
tiny LPs used by FRI most of the time went into cvxpy canonicalisation.  This
module provides the minimal plumbing needed to build the same LPs directly as
CSC matrices and solve them with ``highspy``.

The important optimisation is basis reuse: the relevance-bound problems for
all features of one dataset share the exact same constraint matrix and only
change a linear objective.  Keeping a :class:`HighsSolver` per matrix makes
re-optimisation a few basis pivots instead of a cold LP solve.
"""

from __future__ import annotations

import hashlib
import threading
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import highspy
import numpy as np
from scipy import sparse

INF = highspy.kHighsInf

_SESSION_CACHE: OrderedDict[Any, Tuple[Any, RelevanceSession]] = OrderedDict()
_PRIMARY_BASIS: OrderedDict[Any, Any] = OrderedDict()
_PRIMARY_BASIS_BY_KEY: Dict[Any, OrderedDict[Any, Any]] = {}
_PRIMARY_SESSION: Dict[Any, Any] = {}
_BASELINE_SOLVERS: OrderedDict[Any, HighsSolver] = OrderedDict()
_HIGHS_POOL: List[Any] = []
_CACHE_LOCK: Any = threading.RLock()
_MAX_CACHED_SESSIONS = 256
_MAX_CACHED_BASES = 64
_MAX_CACHED_BASELINE_SOLVERS = 64
_MAX_POOLED_HIGHS = 8


class LPBuilder:
    """Accumulate columns/rows of a linear program and build CSC form."""

    def __init__(self) -> None:
        self._ncol = 0
        self._nrow = 0
        self._col_lb: List[np.ndarray] = []
        self._col_ub: List[np.ndarray] = []
        self._col_cost: List[np.ndarray] = []
        self._row_lb: List[np.ndarray] = []
        self._row_ub: List[np.ndarray] = []
        self._coo_rows: List[np.ndarray] = []
        self._coo_cols: List[np.ndarray] = []
        self._coo_vals: List[np.ndarray] = []

    def add_vars(
        self, count: int, lb: Any = 0.0, ub: Any = INF, cost: Any = 0.0
    ) -> np.ndarray:
        """Add ``count`` columns and return their column index array."""
        count = int(count)
        start = self._ncol
        if count == 0:
            return np.empty(0, dtype=np.int64)
        self._col_lb.append(
            np.broadcast_to(np.asarray(lb, dtype=float), (count,)).copy()
        )
        self._col_ub.append(
            np.broadcast_to(np.asarray(ub, dtype=float), (count,)).copy()
        )
        self._col_cost.append(
            np.broadcast_to(np.asarray(cost, dtype=float), (count,)).copy()
        )
        self._ncol += count
        return np.arange(start, start + count, dtype=np.int64)

    def add_rows(self, count: int, lower: Any = -INF, upper: Any = INF) -> np.ndarray:
        """Add ``count`` rows and return their row index array."""
        count = int(count)
        start = self._nrow
        if count == 0:
            return np.empty(0, dtype=np.int64)
        self._row_lb.append(np.full(count, lower, dtype=float))
        self._row_ub.append(np.full(count, upper, dtype=float))
        self._nrow += count
        return np.arange(start, start + count, dtype=np.int64)

    def add_entries(self, rows: Any, cols: Any, values: Any) -> None:
        """Append COO entries with numpy broadcasting."""
        rows, cols, values = np.broadcast_arrays(
            np.asarray(rows, dtype=np.int64),
            np.asarray(cols, dtype=np.int64),
            np.asarray(values, dtype=float),
        )
        rows = rows.ravel()
        cols = cols.ravel()
        values = values.ravel()
        if values.size == 0:
            return
        mask = values != 0.0
        if not np.all(mask):
            rows = rows[mask]
            cols = cols[mask]
            values = values[mask]
        if values.size:
            self._coo_rows.append(rows)
            self._coo_cols.append(cols)
            self._coo_vals.append(values)

    def add_dense(self, rows: Any, matrix: Any, col_indices: Any) -> None:
        """Add a dense (len(rows) x len(col_indices)) block."""
        matrix = np.asarray(matrix, dtype=float)
        rows = np.asarray(rows, dtype=np.int64)
        col_indices = np.asarray(col_indices, dtype=np.int64)
        nrows = rows.size
        ncols = col_indices.size
        if nrows == 0 or ncols == 0 or matrix.size == 0:
            return
        assert matrix.shape == (nrows, ncols), (matrix.shape, nrows, ncols)
        r = np.repeat(rows, ncols)
        c = np.tile(col_indices, nrows)
        self.add_entries(r, c, matrix.ravel())

    def build(self) -> LPModel:
        col_lb = (
            np.concatenate(self._col_lb) if self._col_lb else np.empty(0, dtype=float)
        )
        col_ub = (
            np.concatenate(self._col_ub) if self._col_ub else np.empty(0, dtype=float)
        )
        col_cost = (
            np.concatenate(self._col_cost)
            if self._col_cost
            else np.empty(0, dtype=float)
        )
        row_lb = (
            np.concatenate(self._row_lb) if self._row_lb else np.empty(0, dtype=float)
        )
        row_ub = (
            np.concatenate(self._row_ub) if self._row_ub else np.empty(0, dtype=float)
        )
        if self._coo_vals:
            rows = np.concatenate(self._coo_rows)
            cols = np.concatenate(self._coo_cols)
            vals = np.concatenate(self._coo_vals)
            a_matrix = sparse.coo_matrix(
                (vals, (rows, cols)), shape=(self._nrow, self._ncol)
            ).tocsc()
        else:
            a_matrix = sparse.csc_matrix((self._nrow, self._ncol))
        return LPModel(
            self._ncol,
            self._nrow,
            col_cost,
            col_lb,
            col_ub,
            row_lb,
            row_ub,
            a_matrix,
        )


class LPModel:
    """Immutable CSC description of a linear program."""

    def __init__(
        self,
        ncol: int,
        nrow: int,
        cost: Any,
        col_lower: Any,
        col_upper: Any,
        row_lower: Any,
        row_upper: Any,
        a_matrix: Any,
    ) -> None:
        self.ncol = int(ncol)
        self.nrow = int(nrow)
        self.cost = np.asarray(cost, dtype=float)
        self.col_lower = np.asarray(col_lower, dtype=float)
        self.col_upper = np.asarray(col_upper, dtype=float)
        self.row_lower = np.asarray(row_lower, dtype=float)
        self.row_upper = np.asarray(row_upper, dtype=float)
        self.a_matrix = a_matrix.tocsc()
        self._a_start = self.a_matrix.indptr.astype(np.int32, copy=False)
        self._a_index = self.a_matrix.indices.astype(np.int32, copy=False)
        self._a_value = self.a_matrix.data.astype(float, copy=False)
        self._integrality = np.zeros(self.ncol, dtype=np.int32)

    def pass_to_highs(self, highs: Any) -> Any:
        """Pass the model directly from numpy arrays (avoids HighsLp overhead)."""
        return highs.passModel(
            self.ncol,
            self.nrow,
            int(self.a_matrix.nnz),
            int(highspy.MatrixFormat.kColwise),
            1,  # kMinimize
            0.0,
            self.cost,
            self.col_lower,
            self.col_upper,
            self.row_lower,
            self.row_upper,
            self._a_start,
            self._a_index,
            self._a_value,
            self._integrality,
        )


class LPResult:
    __slots__ = ("objective", "optimal", "row_dual", "status", "x")

    def __init__(
        self,
        optimal: bool,
        status: Any,
        objective: Optional[float] = None,
        x: Optional[np.ndarray] = None,
        row_dual: Optional[np.ndarray] = None,
    ) -> None:
        self.optimal = optimal
        self.status = status
        self.objective = objective
        self.x = x
        self.row_dual = row_dual


_TERMINAL_STATUSES = (
    highspy.HighsModelStatus.kOptimal,
    highspy.HighsModelStatus.kInfeasible,
    highspy.HighsModelStatus.kUnbounded,
    highspy.HighsModelStatus.kUnboundedOrInfeasible,
)


def _make_highs(presolve: str = "off") -> Any:
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", presolve)
    # Faster simplex strategy for these small LPs.  Strategy 0 scaling can
    # misclassify feasible LPs as infeasible; strategy 4 keeps scaling on.
    h.setOptionValue("simplex_strategy", 4)
    h.setOptionValue("simplex_scale_strategy", 4)
    return h


def _acquire_highs(presolve: str = "off") -> Any:
    with _CACHE_LOCK:
        h = None if not _HIGHS_POOL else _HIGHS_POOL.pop()
    if h is None:
        return _make_highs(presolve=presolve)
    h.setOptionValue("presolve", presolve)
    return h


def _release_highs(highs: Any) -> None:
    with _CACHE_LOCK:
        if len(_HIGHS_POOL) < _MAX_POOLED_HIGHS:
            _HIGHS_POOL.append(highs)


class HighsSolver:
    """Thin wrapper around a HiGHS instance that keeps its model alive."""

    def __init__(self, model: LPModel, presolve: str = "off") -> None:
        self._lock = threading.RLock()
        self.model = model
        self.highs = _acquire_highs(presolve=presolve)
        model.pass_to_highs(self.highs)
        self._cost = model.cost.copy()
        self._col_lower = model.col_lower.copy()
        self._col_upper = model.col_upper.copy()
        self._row_lower = model.row_lower.copy()
        self._row_upper = model.row_upper.copy()
        self._has_basis = False
        self.status: Any = None
        self.optimal = False
        self.objective: Optional[float] = None

    def acquire(self) -> None:
        self._lock.acquire()

    def release(self) -> None:
        self._lock.release()

    def detach_highs(self) -> Any:
        """Detach the underlying HiGHS object once no caller is using it."""
        with self._lock:
            highs = self.highs
            self.highs = None
            return highs

    def set_cost(self, cost: Any) -> None:
        with self._lock:
            self._set_cost_locked(cost)

    def _set_cost_locked(self, cost: Any) -> None:
        assert self.highs is not None
        cost = np.asarray(cost, dtype=float)
        if cost.shape != self._cost.shape:
            raise ValueError("Objective vector has wrong length.")
        changed = np.flatnonzero(cost != self._cost)
        if changed.size:
            self.highs.changeColsCost(
                int(changed.size),
                changed.astype(np.int32),
                cost[changed],
            )
            self._cost = cost.copy()

    def set_col_bounds(self, col_lower: Any = None, col_upper: Any = None) -> None:
        with self._lock:
            self._set_col_bounds_locked(col_lower, col_upper)

    def _set_col_bounds_locked(
        self, col_lower: Any = None, col_upper: Any = None
    ) -> None:
        if col_lower is None and col_upper is None:
            return
        assert self.highs is not None
        lower = (
            self._col_lower if col_lower is None else np.asarray(col_lower, dtype=float)
        )
        upper = (
            self._col_upper if col_upper is None else np.asarray(col_upper, dtype=float)
        )
        if lower.shape != self._col_lower.shape or upper.shape != self._col_upper.shape:
            raise ValueError("Column bound vectors have wrong length.")
        changed = np.flatnonzero(
            (lower != self._col_lower) | (upper != self._col_upper)
        )
        if changed.size:
            self.highs.changeColsBounds(
                int(changed.size),
                changed.astype(np.int32),
                lower[changed],
                upper[changed],
            )
            self._col_lower = lower.copy()
            self._col_upper = upper.copy()

    def set_row_bounds(self, row_lower: Any = None, row_upper: Any = None) -> None:
        with self._lock:
            self._set_row_bounds_locked(row_lower, row_upper)

    def _set_row_bounds_locked(
        self, row_lower: Any = None, row_upper: Any = None
    ) -> None:
        if row_lower is None and row_upper is None:
            return
        assert self.highs is not None
        lower = (
            self._row_lower if row_lower is None else np.asarray(row_lower, dtype=float)
        )
        upper = (
            self._row_upper if row_upper is None else np.asarray(row_upper, dtype=float)
        )
        if lower.shape != self._row_lower.shape or upper.shape != self._row_upper.shape:
            raise ValueError("Row bound vectors have wrong length.")
        changed = np.flatnonzero(
            (lower != self._row_lower) | (upper != self._row_upper)
        )
        if changed.size:
            self.highs.changeRowsBounds(
                int(changed.size),
                changed.astype(np.int32),
                lower[changed],
                upper[changed],
            )
            self._row_lower = lower.copy()
            self._row_upper = upper.copy()

    def _solve_locked(
        self,
        cost: Any = None,
        col_lower: Any = None,
        col_upper: Any = None,
        row_lower: Any = None,
        row_upper: Any = None,
        basis: Any = None,
    ) -> bool:
        if self.highs is None:
            raise RuntimeError("HiGHS solver has been released.")
        if cost is not None:
            self._set_cost_locked(cost)
        self._set_col_bounds_locked(col_lower=col_lower, col_upper=col_upper)
        self._set_row_bounds_locked(row_lower=row_lower, row_upper=row_upper)
        if self.model.ncol == 0:
            feasible = bool(
                np.all(self._row_lower <= 0.0) and np.all(self._row_upper >= 0.0)
            )
            self.status = (
                highspy.HighsModelStatus.kOptimal
                if feasible
                else highspy.HighsModelStatus.kInfeasible
            )
            self.optimal = feasible
            self.objective = 0.0 if feasible else None
            return self.optimal
        recycled = self._has_basis
        if basis is not None:
            try:
                self.highs.setBasis(basis)
                recycled = True
            except Exception:
                basis = None
        self.highs.run()
        status = self.highs.getModelStatus()
        if status not in _TERMINAL_STATUSES and recycled:
            # Unexpected solver status after a recycled basis: retry cold.
            self.highs.clearSolver()
            self.highs.run()
            status = self.highs.getModelStatus()
        self._has_basis = True
        self.status = status
        self.optimal = status == highspy.HighsModelStatus.kOptimal
        if self.optimal:
            self.objective = float(self.highs.getObjectiveValue())
        else:
            self.objective = None
        return self.optimal

    def _result_locked(self) -> LPResult:
        if self.model.ncol == 0:
            if not self.optimal:
                return LPResult(False, self.status)
            return LPResult(
                True,
                self.status,
                self.objective,
                np.empty(0, dtype=float),
                np.zeros(self.model.nrow, dtype=float),
            )
        if not self.optimal:
            return LPResult(False, self.status)
        assert self.highs is not None
        sol = self.highs.getSolution()
        return LPResult(
            True,
            self.status,
            self.objective,
            np.asarray(sol.col_value, dtype=float).copy(),
            np.asarray(sol.row_dual, dtype=float).copy(),
        )

    def solve(
        self,
        cost: Any = None,
        col_lower: Any = None,
        col_upper: Any = None,
        row_lower: Any = None,
        row_upper: Any = None,
        basis: Any = None,
    ) -> bool:
        with self._lock:
            return self._solve_locked(
                cost=cost,
                col_lower=col_lower,
                col_upper=col_upper,
                row_lower=row_lower,
                row_upper=row_upper,
                basis=basis,
            )

    def solve_and_result(
        self,
        cost: Any = None,
        col_lower: Any = None,
        col_upper: Any = None,
        row_lower: Any = None,
        row_upper: Any = None,
        basis: Any = None,
    ) -> LPResult:
        """Update, solve, and snapshot the result under one lock."""
        with self._lock:
            self._solve_locked(
                cost=cost,
                col_lower=col_lower,
                col_upper=col_upper,
                row_lower=row_lower,
                row_upper=row_upper,
                basis=basis,
            )
            return self._result_locked()

    def solve_with_basis(
        self,
        cost: Any = None,
        col_lower: Any = None,
        col_upper: Any = None,
        row_lower: Any = None,
        row_upper: Any = None,
        basis: Any = None,
    ) -> Tuple[LPResult, Any]:
        """Update, solve, snapshot result and basis under one lock."""
        with self._lock:
            self._solve_locked(
                cost=cost,
                col_lower=col_lower,
                col_upper=col_upper,
                row_lower=row_lower,
                row_upper=row_upper,
                basis=basis,
            )
            result = self._result_locked()
            assert self.highs is not None
            cached_basis = (
                self.highs.getBasis() if self.optimal and self.model.ncol > 0 else None
            )
            return result, cached_basis

    def get_basis(self) -> Any:
        with self._lock:
            assert self.highs is not None
            return self.highs.getBasis()

    def result(self) -> LPResult:
        with self._lock:
            return self._result_locked()


def solve_model(
    model: LPModel, presolve: str = "off", basis: Optional[Any] = None
) -> LPResult:
    """Solve an :class:`LPModel` once and return an :class:`LPResult`."""
    solver = HighsSolver(model, presolve=presolve)
    return solver.solve_and_result(basis=basis)


def baseline_key(model_name: str, *arrays: Any, extra: Any = ()) -> bytes:
    """Build a content key for an LP matrix baseline solver cache entry."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(repr((str(model_name), extra)).encode())
    for array in arrays:
        arr = np.asarray(array)
        if arr.dtype == object:
            digest.update(repr((arr.shape, arr.dtype.str, arr.tolist())).encode())
        else:
            arr = np.ascontiguousarray(arr)
            digest.update(repr((arr.shape, arr.dtype.str)).encode())
            digest.update(arr.tobytes())
    return digest.digest()


def _release_solver_highs(solver: Any) -> None:
    highs = solver.detach_highs()
    if highs is not None:
        _release_highs(highs)


def solve_cached_model(
    cache_key: Any,
    builder: Callable[[], LPModel],
    cost: Any,
    col_lower: Any,
    col_upper: Any,
    row_lower: Any,
    row_upper: Any,
    presolve: str = "off",
) -> LPResult:
    """Solve a baseline LP, reusing a warm-started solver for the same matrix.

    ``builder`` returns an :class:`LPModel` only on a cache miss.  Objective
    and variable/row bounds are always applied to the cached solver, so
    hyperparameters that only affect costs or bounds reuse the same matrix.
    """
    cost = np.asarray(cost, dtype=float)
    evicted: Optional[HighsSolver] = None
    with _CACHE_LOCK:
        solver = _BASELINE_SOLVERS.get(cache_key)
        if solver is None:
            model = builder()
            solver = HighsSolver(model, presolve=presolve)
            _BASELINE_SOLVERS[cache_key] = solver
            _BASELINE_SOLVERS.move_to_end(cache_key)
            while len(_BASELINE_SOLVERS) > _MAX_CACHED_BASELINE_SOLVERS:
                _, evicted = _BASELINE_SOLVERS.popitem(last=False)
        else:
            _BASELINE_SOLVERS.move_to_end(cache_key)
        # Pin the solver before releasing the cache lock: eviction/clear must
        # wait until this complete update-solve-result sequence is finished.
        solver.acquire()
    try:
        result = solver.solve_and_result(
            cost=cost,
            col_lower=col_lower,
            col_upper=col_upper,
            row_lower=row_lower,
            row_upper=row_upper,
        )
    finally:
        solver.release()
        if evicted is not None:
            _release_solver_highs(evicted)
    return result


def solve_min_t_ge(
    model: LPModel, expressions: Sequence[Sequence[Tuple[int, float]]]
) -> Tuple[bool, Optional[float]]:
    """Solve ``min t`` s.t. base LP and ``t >= e`` for every expression e.

    ``expressions`` is a list of linear forms; each form is an iterable of
    ``(column_index, coefficient)`` pairs.  Used for the few LUPI relevance
    problems whose objective is a max of several signed variables.
    """
    nbase = model.ncol
    n_extra = len(expressions)
    base_a = model.a_matrix
    # New rows for t >= expression: -expression + t >= 0
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for row_i, terms in enumerate(expressions):
        for col, coef in terms:
            rows.append(row_i)
            cols.append(int(col))
            vals.append(-float(coef))
        rows.append(row_i)
        cols.append(nbase)
        vals.append(1.0)
    extra_block = sparse.coo_matrix(
        (
            np.asarray(vals, dtype=float),
            (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)),
        ),
        shape=(n_extra, nbase + 1),
    ).tocsc()
    base_padded = sparse.hstack(
        [base_a, sparse.csc_matrix((model.nrow, 1))], format="csc"
    )
    a_matrix = sparse.vstack([base_padded, extra_block], format="csc")

    cost = np.zeros(nbase + 1, dtype=float)
    cost[nbase] = 1.0
    col_lower = np.concatenate([model.col_lower, [0.0]])
    col_upper = np.concatenate([model.col_upper, [INF]])
    row_lower = np.concatenate([model.row_lower, np.zeros(n_extra)])
    row_upper = np.concatenate([model.row_upper, np.full(n_extra, INF)])

    augmented = LPModel(
        nbase + 1,
        model.nrow + n_extra,
        cost,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        a_matrix,
    )
    res = solve_model(augmented)
    if not res.optimal:
        return False, None
    assert res.objective is not None
    return True, float(res.objective)


class RelevanceSession:
    """Shared solver state for all relevance objects on one LP matrix."""

    def __init__(
        self, model: LPModel, meta: Dict[str, Any], structural_key: Any, primary: bool
    ) -> None:
        self._lock = threading.RLock()
        self.model = model
        self.meta = meta
        self.structural_key = structural_key
        self.primary = primary
        self.cache: Dict[Any, Any] = {}
        self.solver = HighsSolver(model)
        self._started = False
        self.infeasible = False

    def close(self) -> None:
        """Release the underlying HiGHS instance after any active solve."""
        with self._lock:
            _release_solver_highs(self.solver)

    def _initial_basis(self) -> Any:
        with _CACHE_LOCK:
            return _PRIMARY_BASIS.get(self.structural_key)

    def _request_basis(self, request_key: Any) -> Any:
        with _CACHE_LOCK:
            bases = _PRIMARY_BASIS_BY_KEY.get(self.structural_key)
            if bases is None:
                return None
            return bases.get(request_key)

    def _remember_basis(self, basis: Any, request_key: Optional[Any] = None) -> None:
        if basis is None:
            return
        with _CACHE_LOCK:
            _PRIMARY_BASIS[self.structural_key] = basis
            if request_key is not None:
                bases = _PRIMARY_BASIS_BY_KEY.setdefault(
                    self.structural_key, OrderedDict()
                )
                bases[request_key] = basis
                while len(bases) > 512:
                    bases.popitem(last=False)
            _PRIMARY_BASIS.move_to_end(self.structural_key)
            while len(_PRIMARY_BASIS) > _MAX_CACHED_BASES:
                evicted_key, _ = _PRIMARY_BASIS.popitem(last=False)
                _PRIMARY_BASIS_BY_KEY.pop(evicted_key, None)

    def _solve(
        self, cost: np.ndarray, request_key: Any
    ) -> Tuple[bool, Optional[float]]:
        with self._lock:
            if self.infeasible:
                return False, None
            if self.solver.highs is None:
                self.solver = HighsSolver(self.model)
                self._started = False
                self.infeasible = False
            basis = None
            if not self._started:
                if not self.primary:
                    # For probe matrices, start from the basis the unpermuted
                    # base problem used for the same request.
                    basis = self._request_basis(request_key)
                if basis is None:
                    basis = self._initial_basis()
            self._started = True
            result, current_basis = self.solver.solve_with_basis(cost=cost, basis=basis)
            if result.optimal:
                if self.primary and current_basis is not None:
                    self._remember_basis(current_basis, request_key)
                assert result.objective is not None
                return True, float(result.objective)
            if result.status == highspy.HighsModelStatus.kInfeasible:
                self.infeasible = True
            return False, None

    def max_linear(
        self, cache_key: Any, terms: Sequence[Tuple[int, float]]
    ) -> Tuple[bool, Optional[float]]:
        """Maximise a linear form; returns (optimal, max_value)."""
        with self._lock:
            if cache_key in self.cache:
                return self.cache[cache_key]
            cost = np.zeros(self.model.ncol, dtype=float)
            for col, coef in terms:
                cost[int(col)] -= float(coef)
            ok, min_value = self._solve(cost, cache_key)
            result: Tuple[bool, Optional[float]] = (
                (False, None) if not ok else (True, -cast(float, min_value))
            )
            self.cache[cache_key] = result
            return result

    def get_cached(self, cache_key: Any) -> Any:
        with self._lock:
            return self.cache.get(cache_key)

    def store_cached(self, cache_key: Any, result: Any) -> Any:
        with self._lock:
            self.cache[cache_key] = result
            return result


def _release_session_highs(session: Any) -> None:
    session.close()


def _cleanup_session(
    key: Any, structural_key: Any, was_primary: bool
) -> Callable[[Any], None]:
    def _callback(_ref: Any) -> None:
        with _CACHE_LOCK:
            entry = _SESSION_CACHE.pop(key, None)
            if was_primary and _PRIMARY_SESSION.get(structural_key) == key:
                _PRIMARY_SESSION.pop(structural_key, None)
        if entry is not None:
            _release_session_highs(entry[1])

    return _callback


def get_relevance_session(
    session_key: Any,
    structural_key: Any,
    builder: Callable[[], Tuple[LPModel, Dict[str, Any]]],
    data_ref: Any,
) -> RelevanceSession:
    """Return/create a cached :class:`RelevanceSession`.

    ``builder`` is called without arguments only on a cache miss and must
    return ``(LPModel, meta)``.  ``data_ref`` is used for weak-reference cache
    eviction so that old dataset matrices are not kept alive.
    """
    with _CACHE_LOCK:
        entry = _SESSION_CACHE.get(session_key)
        if entry is not None:
            _SESSION_CACHE.move_to_end(session_key)
            return entry[1]
        model, meta = builder()
        primary = structural_key not in _PRIMARY_SESSION
        if primary:
            _PRIMARY_SESSION[structural_key] = session_key
        session = RelevanceSession(model, meta, structural_key, primary)
        try:
            callback = _cleanup_session(session_key, structural_key, primary)
            ref = weakref.ref(data_ref, callback)
            _SESSION_CACHE[session_key] = (ref, session)
        except TypeError:
            _SESSION_CACHE[session_key] = (None, session)
        _SESSION_CACHE.move_to_end(session_key)
        evicted: List[RelevanceSession] = []
        while len(_SESSION_CACHE) > _MAX_CACHED_SESSIONS:
            old_key, old_entry = _SESSION_CACHE.popitem(last=False)
            if old_entry[1].primary:
                sk = old_entry[1].structural_key
                if _PRIMARY_SESSION.get(sk) == old_key:
                    _PRIMARY_SESSION.pop(sk, None)
            evicted.append(old_entry[1])
    for old_session in evicted:
        _release_session_highs(old_session)
    return session


def clear_cache() -> None:
    """Drop all cached relevance LP sessions and warm-start bases."""
    with _CACHE_LOCK:
        sessions = [entry[1] for entry in _SESSION_CACHE.values()]
        baseline_solvers = list(_BASELINE_SOLVERS.values())
        _SESSION_CACHE.clear()
        _PRIMARY_BASIS.clear()
        _PRIMARY_BASIS_BY_KEY.clear()
        _PRIMARY_SESSION.clear()
        _BASELINE_SOLVERS.clear()
    for session in sessions:
        _release_session_highs(session)
    for solver in baseline_solvers:
        _release_solver_highs(solver)


def add_preset_rows(
    builder: LPBuilder,
    active_presets: Sequence[Tuple[int, float, float]],
    w_pos: np.ndarray,
    w_neg: np.ndarray,
) -> None:
    """Add signed ``w[feature] = w_pos - w_neg`` bounds for active presets."""
    for feature, lower, upper in active_presets:
        pos_col = int(w_pos[feature])
        neg_col = int(w_neg[feature])
        # w >= lower
        row_lo = builder.add_rows(1, lower=float(lower), upper=INF)[0]
        builder.add_entries(row_lo, pos_col, 1.0)
        builder.add_entries(row_lo, neg_col, -1.0)
        # w <= upper
        row_hi = builder.add_rows(1, lower=-INF, upper=float(upper))[0]
        builder.add_entries(row_hi, pos_col, 1.0)
        builder.add_entries(row_hi, neg_col, -1.0)


def build_lp_with_presets(
    ncol: int,
    nrow: int,
    cost: Any,
    col_lower: Any,
    col_upper: Any,
    row_lower: Any,
    row_upper: Any,
    indptr: Any,
    indices: Any,
    values: Any,
    active_presets: Sequence[Tuple[int, float, float]],
    w_pos: np.ndarray,
    w_neg: np.ndarray,
) -> LPModel:
    """Build an LPModel from CSC arrays and append active preset rows."""
    row_lower = np.asarray(row_lower, dtype=float)
    row_upper = np.asarray(row_upper, dtype=float)
    base = sparse.csc_matrix(
        (
            np.asarray(values, dtype=float),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        ),
        shape=(nrow, ncol),
    )
    if not active_presets:
        return LPModel(
            ncol, nrow, cost, col_lower, col_upper, row_lower, row_upper, base
        )
    rows_i: List[int] = []
    cols_i: List[int] = []
    vals_i: List[float] = []
    extra_lower: List[float] = []
    extra_upper: List[float] = []
    # Preset rows are vstacked below the base matrix, so their COO row
    # indices are local to this block and start at 0.
    row_offset = 0
    for feature, lower, upper in active_presets:
        pos_col = int(w_pos[int(feature)])
        neg_col = int(w_neg[int(feature)])
        # w >= lower
        rows_i.extend([row_offset, row_offset])
        cols_i.extend([pos_col, neg_col])
        vals_i.extend([1.0, -1.0])
        extra_lower.append(float(lower))
        extra_upper.append(INF)
        row_offset += 1
        # w <= upper
        rows_i.extend([row_offset, row_offset])
        cols_i.extend([pos_col, neg_col])
        vals_i.extend([1.0, -1.0])
        extra_lower.append(-INF)
        extra_upper.append(float(upper))
        row_offset += 1
    preset_matrix = sparse.coo_matrix(
        (vals_i, (rows_i, cols_i)), shape=(len(extra_lower), ncol)
    ).tocsc()
    a_matrix = sparse.vstack([base, preset_matrix], format="csc")
    row_lower = np.concatenate([row_lower, np.asarray(extra_lower, dtype=float)])
    row_upper = np.concatenate([row_upper, np.asarray(extra_upper, dtype=float)])
    return LPModel(
        ncol,
        nrow + len(extra_lower),
        cost,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        a_matrix,
    )
