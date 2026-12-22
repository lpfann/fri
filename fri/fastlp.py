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

import hashlib
import threading
import weakref
from collections import OrderedDict

import highspy
import numpy as np
from scipy import sparse

INF = highspy.kHighsInf

_SESSION_CACHE = OrderedDict()
_PRIMARY_BASIS = OrderedDict()
_PRIMARY_BASIS_BY_KEY = {}
_PRIMARY_SESSION = {}
_BASELINE_SOLVERS = OrderedDict()
_HIGHS_POOL = []
_CACHE_LOCK = threading.RLock()
_MAX_CACHED_SESSIONS = 256
_MAX_CACHED_BASES = 64
_MAX_CACHED_BASELINE_SOLVERS = 64
_MAX_POOLED_HIGHS = 8


class LPBuilder:
    """Accumulate columns/rows of a linear program and build CSC form."""

    def __init__(self):
        self._ncol = 0
        self._nrow = 0
        self._col_lb = []
        self._col_ub = []
        self._col_cost = []
        self._row_lb = []
        self._row_ub = []
        self._coo_rows = []
        self._coo_cols = []
        self._coo_vals = []

    def add_vars(self, count, lb=0.0, ub=INF, cost=0.0):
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

    def add_rows(self, count, lower=-INF, upper=INF):
        """Add ``count`` rows and return their row index array."""
        count = int(count)
        start = self._nrow
        if count == 0:
            return np.empty(0, dtype=np.int64)
        self._row_lb.append(np.full(count, lower, dtype=float))
        self._row_ub.append(np.full(count, upper, dtype=float))
        self._nrow += count
        return np.arange(start, start + count, dtype=np.int64)

    def add_entries(self, rows, cols, values):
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

    def add_dense(self, rows, matrix, col_indices):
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

    def build(self):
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
        ncol,
        nrow,
        cost,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        a_matrix,
    ):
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

    def pass_to_highs(self, highs):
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

    def to_highs_lp(self):
        lp = highspy.HighsLp()
        lp.num_col_ = self.ncol
        lp.num_row_ = self.nrow
        lp.col_cost_ = self.cost
        lp.col_lower_ = self.col_lower
        lp.col_upper_ = self.col_upper
        lp.row_lower_ = self.row_lower
        lp.row_upper_ = self.row_upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = self._a_start
        lp.a_matrix_.index_ = self._a_index
        lp.a_matrix_.value_ = self._a_value
        return lp


class LPResult:
    __slots__ = ("optimal", "status", "objective", "x", "row_dual")

    def __init__(self, optimal, status, objective=None, x=None, row_dual=None):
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


def _make_highs(presolve="off"):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", presolve)
    # Faster simplex strategy for these small LPs.  Strategy 0 scaling can
    # misclassify feasible LPs as infeasible; strategy 4 keeps scaling on.
    h.setOptionValue("simplex_strategy", 4)
    h.setOptionValue("simplex_scale_strategy", 4)
    return h


def _acquire_highs(presolve="off"):
    with _CACHE_LOCK:
        if not _HIGHS_POOL:
            h = None
        else:
            h = _HIGHS_POOL.pop()
    if h is None:
        return _make_highs(presolve=presolve)
    h.setOptionValue("presolve", presolve)
    return h


def _release_highs(highs):
    with _CACHE_LOCK:
        if len(_HIGHS_POOL) < _MAX_POOLED_HIGHS:
            _HIGHS_POOL.append(highs)


class HighsSolver:
    """Thin wrapper around a HiGHS instance that keeps its model alive."""

    def __init__(self, model, presolve="off"):
        self.model = model
        self.highs = _acquire_highs(presolve=presolve)
        model.pass_to_highs(self.highs)
        self._cost = model.cost.copy()
        self._col_lower = model.col_lower.copy()
        self._col_upper = model.col_upper.copy()
        self._row_lower = model.row_lower.copy()
        self._row_upper = model.row_upper.copy()
        self._has_basis = False
        self.status = None
        self.optimal = False
        self.objective = None

    def set_cost(self, cost):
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

    def set_col_bounds(self, col_lower=None, col_upper=None):
        if col_lower is None and col_upper is None:
            return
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

    def set_row_bounds(self, row_lower=None, row_upper=None):
        if row_lower is None and row_upper is None:
            return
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

    def solve(
        self,
        cost=None,
        col_lower=None,
        col_upper=None,
        row_lower=None,
        row_upper=None,
        basis=None,
    ):
        if cost is not None:
            self.set_cost(cost)
        self.set_col_bounds(col_lower=col_lower, col_upper=col_upper)
        self.set_row_bounds(row_lower=row_lower, row_upper=row_upper)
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

    def get_basis(self):
        return self.highs.getBasis()

    def result(self):
        if not self.optimal:
            return LPResult(False, self.status)
        sol = self.highs.getSolution()
        return LPResult(
            True,
            self.status,
            self.objective,
            np.asarray(sol.col_value, dtype=float).copy(),
            np.asarray(sol.row_dual, dtype=float).copy(),
        )


def _cost_scale(cost):
    abs_cost = np.abs(cost)
    max_cost = float(abs_cost.max()) if abs_cost.size else 0.0
    if max_cost > 1e4 or (0.0 < max_cost < 1e-4):
        return max_cost
    return 1.0


def solve_model(model, presolve="off", basis=None):
    """Solve an :class:`LPModel` once and return an :class:`LPResult`.

    Extreme objective coefficients (e.g. when scaling constants from the
    hyperparameter search are very large) make HiGHS refuse the LP before it
    starts.  Objective vectors can be uniformly rescaled without changing the
    primal optimum; duals/objective are multiplied back afterwards.
    """
    scale = _cost_scale(model.cost)
    if scale != 1.0:
        scaled_model = LPModel(
            model.ncol,
            model.nrow,
            model.cost / scale,
            model.col_lower,
            model.col_upper,
            model.row_lower,
            model.row_upper,
            model.a_matrix,
        )
    else:
        scaled_model = model
    solver = HighsSolver(scaled_model, presolve=presolve)
    solver.solve(basis=basis)
    result = solver.result()
    if scale != 1.0 and result.optimal:
        result.objective *= scale
        if result.row_dual is not None:
            result.row_dual *= scale
    return result


def baseline_key(model_name, *arrays, extra=()):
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


def solve_cached_model(
    cache_key,
    builder,
    cost,
    col_lower,
    col_upper,
    row_lower,
    row_upper,
    presolve="off",
):
    """Solve a baseline LP, reusing a warm-started solver for the same matrix.

    ``builder`` returns an :class:`LPModel` only on a cache miss.  Objective
    and variable/row bounds are always applied to the cached solver, so
    hyperparameters that only affect costs or bounds reuse the same matrix.
    """
    cost = np.asarray(cost, dtype=float)
    with _CACHE_LOCK:
        solver = _BASELINE_SOLVERS.get(cache_key)
        if solver is None:
            model = builder()
            solver = HighsSolver(model, presolve=presolve)
            _BASELINE_SOLVERS[cache_key] = solver
            _BASELINE_SOLVERS.move_to_end(cache_key)
            while len(_BASELINE_SOLVERS) > _MAX_CACHED_BASELINE_SOLVERS:
                _BASELINE_SOLVERS.popitem(last=False)
        else:
            _BASELINE_SOLVERS.move_to_end(cache_key)
    scale = _cost_scale(cost)
    scaled_cost = cost / scale if scale != 1.0 else cost
    solver.solve(
        cost=scaled_cost,
        col_lower=col_lower,
        col_upper=col_upper,
        row_lower=row_lower,
        row_upper=row_upper,
    )
    result = solver.result()
    if scale != 1.0 and result.optimal:
        result.objective *= scale
        if result.row_dual is not None:
            result.row_dual *= scale
    return result


def solve_min_t_ge(model, expressions):
    """Solve ``min t`` s.t. base LP and ``t >= e`` for every expression e.

    ``expressions`` is a list of linear forms; each form is an iterable of
    ``(column_index, coefficient)`` pairs.  Used for the few LUPI relevance
    problems whose objective is a max of several signed variables.
    """
    nbase = model.ncol
    n_extra = len(expressions)
    base_a = model.a_matrix
    # New rows for t >= expression: -expression + t >= 0
    rows = []
    cols = []
    vals = []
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
    return True, float(res.objective)


class RelevanceSession:
    """Shared solver state for all relevance objects on one LP matrix."""

    def __init__(self, model, meta, structural_key, primary):
        self.model = model
        self.meta = meta
        self.structural_key = structural_key
        self.primary = primary
        self.cache = {}
        self.solver = HighsSolver(model)
        self._started = False
        self.infeasible = False

    def _initial_basis(self):
        with _CACHE_LOCK:
            return _PRIMARY_BASIS.get(self.structural_key)

    def _request_basis(self, request_key):
        with _CACHE_LOCK:
            bases = _PRIMARY_BASIS_BY_KEY.get(self.structural_key)
            if bases is None:
                return None
            return bases.get(request_key)

    def _remember_basis(self, basis, request_key=None):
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
                _PRIMARY_BASIS.popitem(last=False)

    def _solve(self, cost, request_key):
        if self.infeasible:
            return False, None
        basis = None
        if not self._started:
            if not self.primary:
                # For probe matrices, start from the basis the unpermuted
                # base problem used for the same request.
                basis = self._request_basis(request_key)
            if basis is None:
                basis = self._initial_basis()
        self._started = True
        ok = self.solver.solve(cost=cost, basis=basis)
        if ok:
            if self.primary:
                self._remember_basis(self.solver.get_basis(), request_key)
            return True, float(self.solver.objective)
        if self.solver.status == highspy.HighsModelStatus.kInfeasible:
            self.infeasible = True
        return False, None

    def max_linear(self, cache_key, terms):
        """Maximise a linear form; returns (optimal, max_value)."""
        if cache_key in self.cache:
            return self.cache[cache_key]
        cost = np.zeros(self.model.ncol, dtype=float)
        for col, coef in terms:
            cost[int(col)] -= float(coef)
        ok, min_value = self._solve(cost, cache_key)
        if not ok:
            result = (False, None)
        else:
            result = (True, -min_value)
        self.cache[cache_key] = result
        return result

    def min_abs(self, cache_key, pair):
        """Minimize ``|v|`` for a scalar pair; returns (optimal, min_value).

        ``pair`` is ``(pos_col, neg_col, t_col)`` produced by
        :func:`augment_lb_pairs`.  Solves one warm-started LP minimizing only
        the auxiliary ``t_col``.
        """
        if cache_key in self.cache:
            return self.cache[cache_key]
        pos_col, neg_col, t_col = pair
        cost = np.zeros(self.model.ncol, dtype=float)
        cost[int(t_col)] = 1.0
        ok, min_value = self._solve(cost, cache_key)
        if not ok:
            result = (False, None)
        else:
            result = (True, max(0.0, float(min_value)))
        self.cache[cache_key] = result
        return result

    def get_cached(self, cache_key):
        return self.cache.get(cache_key)

    def store_cached(self, cache_key, result):
        self.cache[cache_key] = result
        return result


def _release_session_highs(session):
    solver = getattr(session, "solver", None)
    if solver is not None:
        _release_highs(solver.highs)


def _cleanup_session(key, structural_key, was_primary):
    def _callback(_ref):
        with _CACHE_LOCK:
            entry = _SESSION_CACHE.pop(key, None)
            if was_primary and _PRIMARY_SESSION.get(structural_key) == key:
                _PRIMARY_SESSION.pop(structural_key, None)
        if entry is not None:
            _release_session_highs(entry[1])

    return _callback


def get_relevance_session(session_key, structural_key, builder, data_ref):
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
        while len(_SESSION_CACHE) > _MAX_CACHED_SESSIONS:
            old_key, old_entry = _SESSION_CACHE.popitem(last=False)
            if old_entry[1].primary:
                sk = old_entry[1].structural_key
                if _PRIMARY_SESSION.get(sk) == old_key:
                    _PRIMARY_SESSION.pop(sk, None)
            _release_session_highs(old_entry[1])
        return session


def clear_cache():
    """Drop all cached relevance LP sessions and warm-start bases."""
    with _CACHE_LOCK:
        for entry in _SESSION_CACHE.values():
            _release_session_highs(entry[1])
        for solver in _BASELINE_SOLVERS.values():
            _release_highs(solver.highs)
        _SESSION_CACHE.clear()
        _PRIMARY_BASIS.clear()
        _PRIMARY_BASIS_BY_KEY.clear()
        _PRIMARY_SESSION.clear()
        _BASELINE_SOLVERS.clear()


def augment_lb_pairs(model, meta, pairs):
    """Append one ``t`` column and two rows per scalar pair ``(pos, neg)``.

    ``t`` is nonnegative and constrained by ``t >= pos - neg`` and
    ``t >= neg - pos``, so minimizing only ``t`` yields ``min |v|`` in one LP
    solve while leaving the original feasible set untouched for other solves.
    """
    pair_list = [(int(pos), int(neg)) for pos, neg in pairs]
    if not pair_list:
        return model, meta
    m = len(pair_list)
    ncol = model.ncol
    nrow = model.nrow

    base_padded = sparse.hstack(
        [model.a_matrix, sparse.csc_matrix((nrow, m))], format="csc"
    )
    rows = []
    cols = []
    vals = []
    for i, (pos, neg) in enumerate(pair_list):
        r0 = 2 * i
        r1 = r0 + 1
        t_col = ncol + i
        # row0: pos - neg - t <= 0
        rows.extend([r0, r0, r0])
        cols.extend([pos, neg, t_col])
        vals.extend([1.0, -1.0, -1.0])
        # row1: -pos + neg - t <= 0
        rows.extend([r1, r1, r1])
        cols.extend([pos, neg, t_col])
        vals.extend([-1.0, 1.0, -1.0])
    extra_block = sparse.coo_matrix(
        (
            np.asarray(vals, dtype=float),
            (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)),
        ),
        shape=(2 * m, ncol + m),
    ).tocsc()
    a_matrix = sparse.vstack([base_padded, extra_block], format="csc")

    cost = np.concatenate([model.cost, np.zeros(m, dtype=float)])
    col_lower = np.concatenate([model.col_lower, np.zeros(m, dtype=float)])
    col_upper = np.concatenate([model.col_upper, np.full(m, INF, dtype=float)])
    row_lower = np.concatenate([model.row_lower, np.full(2 * m, -INF, dtype=float)])
    row_upper = np.concatenate([model.row_upper, np.zeros(2 * m, dtype=float)])

    augmented = LPModel(
        ncol + m,
        nrow + 2 * m,
        cost,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        a_matrix,
    )
    lb_pairs = dict(meta.get("lb_pairs", {}))
    for i, pair in enumerate(pair_list):
        lb_pairs[pair] = (pair[0], pair[1], ncol + i)
    meta = dict(meta)
    meta["lb_pairs"] = lb_pairs
    return augmented, meta


def add_preset_rows(builder, active_presets, w_pos, w_neg):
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
    ncol,
    nrow,
    cost,
    col_lower,
    col_upper,
    row_lower,
    row_upper,
    indptr,
    indices,
    values,
    active_presets,
    w_pos,
    w_neg,
):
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
    rows_i = []
    cols_i = []
    vals_i = []
    extra_lower = []
    extra_upper = []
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
