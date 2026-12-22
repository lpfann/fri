from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type

import numpy as np
from scipy import sparse
from sklearn.metrics import make_scorer
from sklearn.utils import check_X_y

from fri.fastlp import (
    INF,
    LPModel,
    RelevanceSession,
    baseline_key,
    build_lp_with_presets,
    solve_cached_model,
)

from .base_cvxproblem import Relevance_CVXProblem
from .base_initmodel import InitModel
from .base_type import ProblemType


class OrdinalRegression(ProblemType):
    """
    Ordinal regression problem type for FRI.
    """

    @classmethod
    def parameters(cls) -> List[str]:
        """
        Get parameters for ordinal regression.
        """
        return ["C"]

    @property
    def get_initmodel_template(cls) -> Type[OrdinalRegression_SVM]:
        """
        Get initial model template.
        """
        return OrdinalRegression_SVM

    @property
    def get_cvxproblem_template(cls) -> Type[OrdinalRegression_Relevance_Bound]:
        """
        Get CVX problem template.
        """
        return OrdinalRegression_Relevance_Bound

    def relax_factors(cls) -> List[str]:
        """
        Get relaxation factors.
        """
        return ["loss_slack", "w_l1_slack"]

    def preprocessing(
        self, data: Any, lupi_features: Optional[int] = None, **kwargs: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess data for ordinal regression.
        """
        X, y = data

        # Check that X and y have correct shape
        X, y = check_X_y(X, y)
        if np.min(y) > 0:
            print("First ordinal class has index > 0. Shifting index...")
            y = y - np.min(y)

        return X, y


class OrdinalRegression_SVM(InitModel):
    """
    Ordinal regression SVM model.
    """

    HYPERPARAMETER: ClassVar[Any] = ["C"]

    def __init__(self, C: float = 1) -> None:
        """
        Initialize ordinal regression SVM.
        """
        super().__init__()
        self.C: float = C

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> OrdinalRegression_SVM:
        """
        Fit the ordinal regression model via its LP dual.
        """
        n, d = X.shape
        C = float(self.C)
        X = np.asarray(X, dtype=float)

        self.classes_ = np.unique(y)
        original_bins = sorted(self.classes_)
        n_bins = len(original_bins)
        # Sample -> sorted bin index (0 .. n_bins-1)
        bin_idx = np.searchsorted(original_bins, y)

        # alpha exists for samples not in the last bin (left constraints),
        # beta exists for samples not in the first bin (right constraints).
        a_samples = np.flatnonzero(bin_idx <= n_bins - 2)
        b_samples = np.flatnonzero(bin_idx >= 1)
        na = a_samples.size
        nb = b_samples.size
        ng = max(n_bins - 2, 0)
        ncol = na + nb + ng

        # Columns are laid out in CSC order: alpha, beta, gamma.
        # Rows 0..d-1:     X^T(alpha - beta) <= 1
        # Rows d..2d-1:    -X^T(alpha - beta) <= 1
        # Rows 2d..:       stationarity for b_s boundaries = 0
        nrow = 2 * d + (n_bins - 1)
        col_len_a = 2 * d + 1
        cost = np.concatenate([-np.ones(na + nb), np.zeros(ng)])
        col_lower = np.zeros(ncol, dtype=float)
        col_upper = np.concatenate(
            [np.full(na + nb, C, dtype=float), np.full(ng, INF, dtype=float)]
        )
        row_lower = np.concatenate(
            [np.full(2 * d, -INF, dtype=float), np.zeros(n_bins - 1)]
        )
        row_upper = np.concatenate([np.ones(2 * d, dtype=float), np.zeros(n_bins - 1)])

        def build() -> LPModel:
            index_parts: List[np.ndarray] = []
            value_parts: List[np.ndarray] = []
            counts = np.empty(ncol, dtype=np.int32)
            if na:
                a_rows = np.empty((na, col_len_a), dtype=np.int32)
                a_vals = np.empty((na, col_len_a), dtype=float)
                a_rows[:, : 2 * d] = np.arange(2 * d, dtype=np.int32)[None, :]
                a_rows[:, 2 * d] = 2 * d + bin_idx[a_samples]
                a_vals[:, :d] = X[a_samples]
                a_vals[:, d : 2 * d] = -X[a_samples]
                a_vals[:, 2 * d] = -1.0
                index_parts.append(a_rows.ravel())
                value_parts.append(a_vals.ravel())
                counts[:na] = col_len_a
            if nb:
                b_rows = np.empty((nb, col_len_a), dtype=np.int32)
                b_vals = np.empty((nb, col_len_a), dtype=float)
                b_rows[:, : 2 * d] = np.arange(2 * d, dtype=np.int32)[None, :]
                b_rows[:, 2 * d] = 2 * d + bin_idx[b_samples] - 1
                b_vals[:, :d] = -X[b_samples]
                b_vals[:, d : 2 * d] = X[b_samples]
                b_vals[:, 2 * d] = 1.0
                index_parts.append(b_rows.ravel())
                value_parts.append(b_vals.ravel())
                counts[na : na + nb] = col_len_a
            if ng:
                j = np.arange(ng, dtype=np.int32)
                g_rows = np.stack([2 * d + j, 2 * d + j + 1], axis=1).ravel()
                g_vals = np.tile(np.array([1.0, -1.0]), ng)
                index_parts.append(g_rows)
                value_parts.append(g_vals)
                counts[na + nb :] = 2
            indptr = np.empty(ncol + 1, dtype=np.int32)
            indptr[0] = 0
            if ncol:
                indptr[1:] = np.cumsum(counts, dtype=np.int32)
            index = np.concatenate(index_parts).astype(np.int32)
            values = np.concatenate(value_parts).astype(float)
            a_matrix = sparse.csc_matrix((values, index, indptr), shape=(nrow, ncol))
            return LPModel(
                ncol,
                nrow,
                cost,
                col_lower,
                col_upper,
                row_lower,
                row_upper,
                a_matrix,
            )

        cache_key = baseline_key("OrdinalRegression_SVM", X, y)
        result = solve_cached_model(
            cache_key, build, cost, col_lower, col_upper, row_lower, row_upper
        )
        if not result.optimal:
            raise ValueError(f"Baseline ordinal LP failed: {result.status}")

        assert result.row_dual is not None
        rd = result.row_dual
        w = rd[:d] - rd[d : 2 * d]
        b_s = rd[2 * d : 2 * d + (n_bins - 1)]

        pred = X @ w
        slack_left = np.zeros(n, dtype=float)
        slack_right = np.zeros(n, dtype=float)
        if n_bins >= 2:
            mask_left = bin_idx <= n_bins - 2
            if np.any(mask_left):
                idx = bin_idx[mask_left]
                slack_left[mask_left] = np.maximum(
                    0.0, pred[mask_left] - b_s[idx] + 1.0
                )
            mask_right = bin_idx >= 1
            if np.any(mask_right):
                idx = bin_idx[mask_right]
                slack_right[mask_right] = np.maximum(
                    0.0, b_s[idx - 1] + 1.0 - pred[mask_right]
                )

        self.model_state = {
            "w": w,
            "b_s": np.asarray(b_s),
            "slack": (slack_left, slack_right),
        }

        loss = float(np.sum(slack_left + slack_right))
        w_l1 = float(np.linalg.norm(w, ord=1))
        self.constraints = {"loss": loss, "w_l1": w_l1}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict ordinal class labels.
        """
        w = self.model_state["w"]
        b_s = self.model_state["b_s"]

        scores = np.dot(X, w.T)[np.newaxis]
        bin_thresholds = np.append(b_s, np.inf)

        # If thresholds are smaller than score the value belongs to the bigger bin
        # after subtracting we check for positive elements
        indices = np.sum(scores.T - bin_thresholds >= 0, -1)
        return self.classes_[indices]

    def score(
        self,
        X: np.ndarray,
        y: np.ndarray,
        error_type: str = "mmae",
        return_error: bool = False,
        **kwargs: Any,
    ) -> float:
        """
        Compute ordinal regression score.
        """

        X, y = check_X_y(X, y)

        prediction = self.predict(X)
        score = ordinal_scores(y, prediction, error_type, return_error=return_error)

        return score

    def make_scorer(self) -> Tuple[Any, str]:
        """
        Make scorer for ordinal regression.
        """
        # Use multiple scores for ordinal regression
        mze = make_scorer(ordinal_scores, error_type="mze")
        mae = make_scorer(ordinal_scores, error_type="mae")
        mmae = make_scorer(ordinal_scores, error_type="mmae")
        scorer = {"mze": mze, "mae": mae, "mmae": mmae}
        return scorer, "mmae"


def ordinal_scores(
    y: Any,
    prediction: Any,
    error_type: str,
    return_error: bool = False,
) -> float:
    """Score function for ordinal problems.

    Parameters
    ----------
    y : target class vector
        Truth vector
    prediction : prediction class vector
        Predicted classes
    error_type : str
        Error type "mze","mae","mmae"
    return_error : bool, optional
        Return error (lower is better) or score (inverted, higher is better)

    Returns
    -------
    float
        Error or score depending on 'return_error'

    Raises
    ------
    ValueError
        When using wrong error_type
    """
    n = len(y)
    classes = np.unique(y)
    n_bins = len(classes)
    max_dist = n_bins - 1
    # If only one class available, we dont need to average
    if max_dist == 0:
        error_type = "mze"

    def mze(prediction: Any, y: Any) -> Any:
        """
        Mean zero error.
        """
        return np.sum(prediction != y)

    def mae(prediction: Any, y: Any) -> Any:
        """
        Mean absolute error.
        """
        return np.sum(np.abs(prediction - y))

    # Score based on mean zero-one error
    if error_type == "mze":
        error = mze(prediction, y) / n
        score = 1 - error

    # Score based on mean absolute error
    elif error_type == "mae":
        error = mae(prediction, y) / n
        score = (max_dist - error) / max_dist

    # Score based on macro-averaged mean absolute error
    elif error_type == "mmae":
        sum_error = 0.0
        for i in range(n_bins):
            samples = y == i
            n_samples = np.sum(samples)
            if n_samples > 0:
                bin_error = mae(prediction[samples], y[samples]) / n_samples
                sum_error += bin_error

        error = sum_error / n_bins
        score = (max_dist - error) / max_dist
    else:
        raise ValueError(f"error_type {error_type} not available!'")

    if return_error:
        return error
    else:
        return score


class OrdinalRegression_Relevance_Bound(Relevance_CVXProblem):
    """
    Ordinal regression relevance bound problem.
    """

    l1_w: float
    init_loss: float
    C: float
    n_bins: int

    def init_objective_UB(self, sign: Optional[int] = None, **kwargs: Any) -> None:
        """
        Initialize upper bound objective.
        """
        self._mode = "UB"
        self._sign = sign

    def init_objective_LB(self, **kwargs: Any) -> None:
        """
        Initialize lower bound objective.
        """
        self._mode = "LB"

    def _init_constraints(
        self, parameters: Dict[str, Any], init_model_constraints: Dict[str, float]
    ) -> None:
        self.l1_w = float(init_model_constraints["w_l1"])
        self.init_loss = float(init_model_constraints["loss"])
        self.C = float(parameters["C"])
        self.n_bins = len(np.unique(self.y))

    def _lp_extra_key(self) -> Tuple[int]:
        return (self.n_bins,)

    def _build_base_lp(self) -> Tuple[LPModel, Dict[str, Any]]:
        n, d = self.n, self.d
        X = self.X.astype(float)
        y = self.y
        n_bins = self.n_bins
        n_boundaries = n_bins - 1
        C = self.C

        left_row_for_sample = np.full(n, -1, dtype=np.int32)
        right_row_for_sample = np.full(n, -1, dtype=np.int32)
        left_samples_parts: List[np.ndarray] = []
        left_bins_parts: List[np.ndarray] = []
        right_samples_parts: List[np.ndarray] = []
        right_bins_parts: List[np.ndarray] = []
        row_pos = 0
        for i in range(n_bins - 1):
            idx = np.where(y == i)[0]
            if idx.size == 0:
                continue
            rows = np.arange(row_pos, row_pos + idx.size, dtype=np.int32)
            left_row_for_sample[idx] = rows
            left_samples_parts.append(idx)
            left_bins_parts.append(np.full(idx.size, i, dtype=np.int32))
            row_pos += idx.size
        n_left = row_pos
        for i in range(1, n_bins):
            idx = np.where(y == i)[0]
            if idx.size == 0:
                continue
            rows = np.arange(row_pos, row_pos + idx.size, dtype=np.int32)
            right_row_for_sample[idx] = rows
            right_samples_parts.append(idx)
            right_bins_parts.append(np.full(idx.size, i, dtype=np.int32))
            row_pos += idx.size
        n_right = row_pos - n_left
        left_samples = (
            np.concatenate(left_samples_parts)
            if left_samples_parts
            else np.empty(0, dtype=np.int64)
        )
        right_samples = (
            np.concatenate(right_samples_parts)
            if right_samples_parts
            else np.empty(0, dtype=np.int64)
        )
        left_row_bins = (
            np.concatenate(left_bins_parts)
            if left_bins_parts
            else np.empty(0, dtype=np.int32)
        )
        right_row_bins = (
            np.concatenate(right_bins_parts)
            if right_bins_parts
            else np.empty(0, dtype=np.int32)
        )
        n_constraint_rows = n_left + n_right
        n_asc = max(n_bins - 2, 0)
        asc_start = n_constraint_rows
        loss_row = asc_start + n_asc
        l1_row = loss_row + 1
        nrow = l1_row + 1

        wp = np.arange(0, d, dtype=np.int64)
        wn = np.arange(d, 2 * d, dtype=np.int64)
        b_s_cols = np.arange(2 * d, 2 * d + n_boundaries, dtype=np.int64)
        sL_col = 2 * d + n_boundaries
        sR_col = sL_col + n
        ncol = sR_col + n

        # wp/wn columns
        w_vals = np.empty((2 * d, n_constraint_rows + 1), dtype=float)
        w_vals[:, :] = 0.0
        if n_left:
            XL = X[left_samples]
            w_vals[:d, :n_left] = XL.T
            w_vals[d:, :n_left] = -XL.T
        if n_right:
            XR = X[right_samples]
            w_vals[:d, n_left:n_constraint_rows] = -XR.T
            w_vals[d:, n_left:n_constraint_rows] = XR.T
        w_vals[:, n_constraint_rows] = 1.0
        w_idx_template = np.concatenate(
            [
                np.arange(n_constraint_rows, dtype=np.int32),
                np.array([l1_row], dtype=np.int32),
            ]
        )
        w_idx = np.broadcast_to(w_idx_template[None, :], (2 * d, w_idx_template.size))

        index_parts: List[np.ndarray] = [w_idx.ravel()]
        value_parts: List[np.ndarray] = [w_vals.ravel()]
        counts_parts: List[np.ndarray] = [
            np.full(2 * d, w_idx_template.size, dtype=np.int32)
        ]

        # b_s columns
        for i in range(n_boundaries):
            rows_i_list: List[np.ndarray] = []
            vals_i_list: List[np.ndarray] = []
            left_rows = np.where(left_row_bins == i)[0].astype(np.int32)
            if left_rows.size:
                rows_i_list.append(left_rows)
                vals_i_list.append(-np.ones(left_rows.size, dtype=float))
            right_local = np.where(right_row_bins == i + 1)[0]
            if right_local.size:
                rows_i_list.append((n_left + right_local).astype(np.int32))
                vals_i_list.append(np.ones(right_local.size, dtype=float))
            if i > 0 and (i - 1) < n_asc:
                rows_i_list.append(np.array([asc_start + i - 1], dtype=np.int32))
                vals_i_list.append(np.array([-1.0]))
            if i < n_asc:
                rows_i_list.append(np.array([asc_start + i], dtype=np.int32))
                vals_i_list.append(np.array([1.0]))
            if rows_i_list:
                rr = np.concatenate(rows_i_list)
                vv = np.concatenate(vals_i_list)
                order = np.argsort(rr, kind="stable")
                rr = rr[order]
                vv = vv[order]
            else:
                rr = np.empty(0, dtype=np.int32)
                vv = np.empty(0, dtype=float)
            index_parts.append(rr)
            value_parts.append(vv)
            counts_parts.append(np.array([rr.size], dtype=np.int32))

        # slack_left columns
        has_left = left_row_for_sample >= 0
        counts_sL = 1 + has_left.astype(np.int32)
        starts_L = np.empty(n + 1, dtype=np.int64)
        starts_L[0] = 0
        starts_L[1:] = np.cumsum(counts_sL)
        total_L = int(starts_L[-1])
        sL_idx = np.empty(total_L, dtype=np.int32)
        sL_val = np.empty(total_L, dtype=float)
        last_L = starts_L[1:] - 1
        sL_idx[last_L] = loss_row
        sL_val[last_L] = C
        first_L = starts_L[:-1][has_left]
        sL_idx[first_L] = left_row_for_sample[has_left]
        sL_val[first_L] = -1.0
        index_parts.append(sL_idx)
        value_parts.append(sL_val)
        counts_parts.append(counts_sL)

        # slack_right columns
        has_right = right_row_for_sample >= 0
        counts_sR = 1 + has_right.astype(np.int32)
        starts_R = np.empty(n + 1, dtype=np.int64)
        starts_R[0] = 0
        starts_R[1:] = np.cumsum(counts_sR)
        total_R = int(starts_R[-1])
        sR_idx = np.empty(total_R, dtype=np.int32)
        sR_val = np.empty(total_R, dtype=float)
        last_R = starts_R[1:] - 1
        sR_idx[last_R] = loss_row
        sR_val[last_R] = C
        first_R = starts_R[:-1][has_right]
        sR_idx[first_R] = right_row_for_sample[has_right]
        sR_val[first_R] = -1.0
        index_parts.append(sR_idx)
        value_parts.append(sR_val)
        counts_parts.append(counts_sR)

        counts = np.concatenate(counts_parts)
        assert counts.size == ncol
        indptr = np.empty(ncol + 1, dtype=np.int32)
        indptr[0] = 0
        indptr[1:] = np.cumsum(counts, dtype=np.int32)
        indices = np.concatenate(index_parts).astype(np.int32)
        values = np.concatenate(value_parts).astype(float)

        row_lower = np.full(nrow, -INF, dtype=float)
        row_upper = np.empty(nrow, dtype=float)
        row_upper[:n_constraint_rows] = -1.0
        if n_asc:
            row_upper[asc_start : asc_start + n_asc] = 0.0
        row_upper[loss_row] = C * self.init_loss
        row_upper[l1_row] = self.l1_w

        cost = np.zeros(ncol, dtype=float)
        col_lower = np.zeros(ncol, dtype=float)
        col_lower[b_s_cols] = -INF
        col_upper = np.full(ncol, INF, dtype=float)

        lp_model = build_lp_with_presets(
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
            self._active_presets,
            wp,
            wn,
        )
        meta = {"wp": wp, "wn": wn}
        return lp_model, meta

    def _solve_request(self, session: RelevanceSession, meta: Dict[str, Any]) -> None:
        k = self.current_feature
        wp = int(meta["wp"][k])
        wn = int(meta["wn"][k])
        var_key = (wp, wn)
        if self._mode == "LB":
            solved, value = self._solve_scalar_lb(session, var_key, wp, wn)
        else:
            solved, value = self._solve_scalar_ub(session, var_key, wp, wn, self._sign)
        self._set_solved(solved, value)
