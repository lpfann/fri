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

import threading
import weakref
from collections import OrderedDict

import highspy
import numpy as np
from scipy import sparse

INF = highspy.kHighsInf

_SESSION_CACHE = OrderedDict()
_PRIMARY_BASIS = OrderedDict()
_PRIMARY_SESSION = {}
_CACHE_LOCK = threading.RLock()
_MAX_CACHED_SESSIONS = 256
_MAX_CACHED_BASES = 64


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
            np.concatenate(self._col_lb)
            if self._col_lb
            else np.empty(0, dtype=float)
        )
        col_ub = (
            np.concatenate(self._col_ub)
            if self._col_ub
            else np.empty(0, dtype=float)
        )
        col_cost = (
            np.concatenate(self._col_cost)
            if self._col_cost
            else np.empty(0, dtype=float)
        )
        row_lb = (
            np.concatenate(self._row_lb)
            if self._row_lb
            else np.empty(0, dtype=float)
        )
        row_ub = (
            np.concatenate(self._row_ub)
            if self._row_ub
            else np.empty(0, dtype=float)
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
        lp.a_matrix_.start_ = self.a_matrix.indptr.astype(np.int32)
        lp.a_matrix_.index_ = self.a_matrix.indices.astype(np.int32)
        lp.a_matrix_.value_ = self.a_matrix.data.astype(float)
        return lp


class LPResult:
    __slots__ = ("optimal", "status", "objective", "x", "row_dual")

    def __init__(self, optimal, status, objective=None, x=None, row_dual=None):
        self.optimal = optimal
        self.status = status
        self.objective = objective
        self.x = x
        self.row_dual = row_dual


def _make_highs(presolve="off"):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", presolve)
    return h


class HighsSolver:
    """Thin wrapper around a HiGHS instance that keeps its model alive."""

    def __init__(self, model, presolve="off"):
        self.model = model
        self.highs = _make_highs(presolve=presolve)
        self.highs.passModel(model.to_highs_lp())
        self._cost = model.cost.copy()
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

    def solve(self, cost=None, basis=None):
        if cost is not None:
            self.set_cost(cost)
        if basis is not None:
            try:
                self.highs.setBasis(basis)
            except Exception:
                basis = None
        self.highs.run()
        status = self.highs.getModelStatus()
        if status != highspy.HighsModelStatus.kOptimal and basis is not None:
            # A recycled basis can occasionally lead to an early bad status.
            # Retry cold rather than reporting a false infeasibility.
            self.highs.clearSolver()
            self.highs.run()
            status = self.highs.getModelStatus()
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


def solve_model(model, presolve="off", basis=None):
    """Solve an :class:`LPModel` once and return an :class:`LPResult`."""
    solver = HighsSolver(model, presolve=presolve)
    solver.solve(basis=basis)
    return solver.result()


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
        self.last_basis = None

    def _initial_basis(self):
        with _CACHE_LOCK:
            return _PRIMARY_BASIS.get(self.structural_key)

    def _remember_basis(self, basis):
        if basis is None:
            return
        self.last_basis = basis
        if self.primary:
            with _CACHE_LOCK:
                _PRIMARY_BASIS[self.structural_key] = basis
                _PRIMARY_BASIS.move_to_end(self.structural_key)
                while len(_PRIMARY_BASIS) > _MAX_CACHED_BASES:
                    _PRIMARY_BASIS.popitem(last=False)

    def solve_cost(self, cost, cache_key):
        """Solve min cost (vector) or return cached result."""
        if cache_key in self.cache:
            return self.cache[cache_key]
        basis = None
        if not self._started:
            basis = self._initial_basis()
            self._started = True
        ok = self.solver.solve(cost=cost, basis=basis)
        if ok:
            self._remember_basis(self.solver.get_basis())
            result = (True, float(self.solver.objective))
        else:
            result = (False, None)
        self.cache[cache_key] = result
        return result

    def max_linear(self, cache_key, terms):
        """Maximise a linear form; returns (optimal, max_value)."""
        if cache_key in self.cache:
            return self.cache[cache_key]
        cost = np.zeros(self.model.ncol, dtype=float)
        for col, coef in terms:
            cost[int(col)] -= float(coef)
        ok, min_value = self.solve_cost(cost, ("min", cache_key))
        if not ok:
            result = (False, None)
        else:
            result = (True, -min_value)
        # solve_cost stores under ("min", cache_key); store user-facing key too
        self.cache[cache_key] = result
        return result

    def get_cached(self, cache_key):
        return self.cache.get(cache_key)

    def store_cached(self, cache_key, result):
        self.cache[cache_key] = result
        return result


def _cleanup_session(key, structural_key, was_primary):
    def _callback(_ref):
        with _CACHE_LOCK:
            entry = _SESSION_CACHE.get(key)
            if entry is not None:
                _SESSION_CACHE.pop(key, None)
            if was_primary and _PRIMARY_SESSION.get(structural_key) == key:
                _PRIMARY_SESSION.pop(structural_key, None)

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
        return session


def clear_cache():
    """Drop all cached relevance LP sessions and warm-start bases."""
    with _CACHE_LOCK:
        _SESSION_CACHE.clear()
        _PRIMARY_BASIS.clear()
        _PRIMARY_SESSION.clear()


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
