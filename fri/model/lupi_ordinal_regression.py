from __future__ import annotations

from collections.abc import Iterator
from itertools import product
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type, cast

import numpy as np
from sklearn.metrics import make_scorer
from sklearn.utils import check_X_y

from fri.fastlp import (
    INF,
    LPBuilder,
    LPModel,
    RelevanceSession,
    add_preset_rows,
    baseline_key,
    solve_cached_model,
    solve_min_t_ge,
)
from fri.model.base_cvxproblem import Relevance_CVXProblem
from fri.model.base_lupi import (
    LUPI_Relevance_CVXProblem,
    is_lupi_feature,
    split_dataset,
)
from fri.model.ordinal_regression import (
    OrdinalRegression_Relevance_Bound,
    ordinal_scores,
)

from .base_initmodel import LUPI_InitModel
from .base_type import ProblemType


class LUPI_OrdinalRegression(ProblemType):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._lupi_features: Optional[int] = None

    @property
    def lupi_features(self) -> Optional[int]:
        return self._lupi_features

    @classmethod
    def parameters(cls) -> List[str]:
        return ["C", "scaling_lupi_w"]

    @property
    def get_initmodel_template(cls) -> Type[LUPI_OrdinalRegression_SVM]:
        return LUPI_OrdinalRegression_SVM

    @property
    def get_cvxproblem_template(cls) -> Type[LUPI_OrdinalRegression_Relevance_Bound]:
        return LUPI_OrdinalRegression_Relevance_Bound

    def relax_factors(cls) -> List[str]:
        return ["loss_slack", "w_l1_slack"]

    def preprocessing(
        self, data: Any, lupi_features: Optional[int] = None, **kwargs: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        X, y = data
        d = X.shape[1]

        if lupi_features is None:
            raise ValueError("Argument 'lupi_features' missing in fit() call.")
        if not isinstance(lupi_features, int):
            raise ValueError("Argument 'lupi_features' is not type int.")
        if not 0 < lupi_features < d:
            raise ValueError(
                "Argument 'lupi_features' looks wrong. We need at least 1 priviliged feature (>0) or at least one normal feature."
            )

        self._lupi_features = lupi_features

        # Check that X and y have correct shape
        X, y = check_X_y(X, y)
        if np.min(y) > 0:
            print("First ordinal class has index > 0. Shifting index...")
            y = y - np.min(y)

        return X, y


class LUPI_OrdinalRegression_SVM(LUPI_InitModel):
    HYPERPARAMETER: ClassVar[Any] = ["C", "scaling_lupi_w"]

    def __init__(
        self,
        C: float = 1,
        scaling_lupi_w: float = 1,
        lupi_features: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.scaling_lupi_w = scaling_lupi_w
        self.C = C
        self.lupi_features = lupi_features

    def fit(
        self,
        X_combined: np.ndarray,
        y: np.ndarray,
        /,
        lupi_features: Optional[int] = None,
        **kwargs: Any,
    ) -> LUPI_OrdinalRegression_SVM:
        """

        Parameters
        ----------
        lupi_features : int
            Number of features in dataset which are considered privileged information (PI).
            PI features are expected to be the last features in the dataset.

        """
        if lupi_features is None:
            try:
                lupi_features = self.lupi_features
                self.lupi_features = lupi_features
            except Exception:
                raise ValueError("No amount of lupi features given.") from None
        elif self.lupi_features is None:
            self.lupi_features = lupi_features
        if lupi_features is None:
            raise ValueError("No amount of lupi features given.")
        X_combined = np.asarray(X_combined, dtype=float)
        X, X_priv = split_dataset(X_combined, cast(int, self.lupi_features))
        y = np.asarray(y)
        _, d = X.shape
        d_priv = int(lupi_features)
        self.classes_ = np.unique(y)

        # Get parameters from CV model without any feature contstraints
        C = float(self.C)
        scaling_lupi_w = float(self.scaling_lupi_w)

        get_original_bin_name, n_bins = get_bin_mapping(y)
        n_boundaries = n_bins - 1

        # Groups used by the loss term: all samples in bins 0..B-2 for side 0,
        # and all samples in bins 1..B-1 for side 1.
        idx0_parts: List[np.ndarray] = []
        for left_bin in range(0, n_bins - 1):
            idx0_parts.append(np.where(y == get_original_bin_name[left_bin])[0])
        idx1_parts: List[np.ndarray] = []
        for right_bin in range(1, n_bins):
            idx1_parts.append(np.where(y == get_original_bin_name[right_bin])[0])
        idx0 = np.concatenate(idx0_parts) if idx0_parts else np.empty(0, int)
        idx1 = np.concatenate(idx1_parts) if idx1_parts else np.empty(0, int)
        colsum0 = X_priv[idx0].sum(axis=0) if idx0.size else np.zeros(d_priv)
        colsum1 = X_priv[idx1].sum(axis=0) if idx1.size else np.zeros(d_priv)
        count0 = float(idx0.size)
        count1 = float(idx1.size)

        wp = np.arange(0, d, dtype=np.int64)
        wn = np.arange(d, 2 * d, dtype=np.int64)
        b_s_start = 2 * d
        b_s = np.arange(b_s_start, b_s_start + n_boundaries, dtype=np.int64)
        wp0_start = b_s_start + n_boundaries
        wp0 = np.arange(wp0_start, wp0_start + d_priv, dtype=np.int64)
        wn0 = np.arange(wp0_start + d_priv, wp0_start + 2 * d_priv, dtype=np.int64)
        bias0 = int(wp0_start + 2 * d_priv)
        wp1_start = bias0 + 1
        wp1 = np.arange(wp1_start, wp1_start + d_priv, dtype=np.int64)
        wn1 = np.arange(wp1_start + d_priv, wp1_start + 2 * d_priv, dtype=np.int64)
        bias1 = int(wp1_start + 2 * d_priv)
        ncol = bias1 + 1

        cost = np.zeros(ncol, dtype=float)
        cost[wp] = 0.5
        cost[wn] = 0.5
        cost[wp0] = C * colsum0 + 0.5 * scaling_lupi_w
        cost[wn0] = -C * colsum0 + 0.5 * scaling_lupi_w
        cost[bias0] = C * count0
        cost[wp1] = C * colsum1 + 0.5 * scaling_lupi_w
        cost[wn1] = -C * colsum1 + 0.5 * scaling_lupi_w
        cost[bias1] = C * count1

        col_lower = np.zeros(ncol, dtype=float)
        col_lower[b_s] = -INF
        col_lower[bias0] = -INF
        col_lower[bias1] = -INF
        col_upper = np.full(ncol, INF, dtype=float)

        row_upper_parts: List[np.ndarray] = []
        for left_bin in range(0, n_bins - 1):
            indices = np.where(y == get_original_bin_name[left_bin])[0]
            if indices.size == 0:
                continue  # pragma: no cover
            row_upper_parts.append(np.full(indices.size, -1.0, dtype=float))
            row_upper_parts.append(np.zeros(indices.size, dtype=float))
        for right_bin in range(1, n_bins):
            indices = np.where(y == get_original_bin_name[right_bin])[0]
            if indices.size == 0:
                continue  # pragma: no cover
            row_upper_parts.append(np.full(indices.size, -1.0, dtype=float))
            row_upper_parts.append(np.zeros(indices.size, dtype=float))
        for _ in range(0, n_boundaries - 1):
            row_upper_parts.append(np.zeros(1, dtype=float))
        row_upper = (
            np.concatenate(row_upper_parts)
            if row_upper_parts
            else np.empty(0, dtype=float)
        )
        row_lower = np.full(row_upper.size, -INF, dtype=float)

        def build() -> LPModel:
            builder = LPBuilder()
            builder.add_vars(d, lb=col_lower[wp], ub=col_upper[wp], cost=cost[wp])
            builder.add_vars(d, lb=col_lower[wn], ub=col_upper[wn], cost=cost[wn])
            builder.add_vars(
                n_boundaries,
                lb=col_lower[b_s],
                ub=col_upper[b_s],
                cost=cost[b_s],
            )
            builder.add_vars(
                d_priv, lb=col_lower[wp0], ub=col_upper[wp0], cost=cost[wp0]
            )
            builder.add_vars(
                d_priv, lb=col_lower[wn0], ub=col_upper[wn0], cost=cost[wn0]
            )
            builder.add_vars(
                1, lb=col_lower[bias0], ub=col_upper[bias0], cost=cost[bias0]
            )
            builder.add_vars(
                d_priv, lb=col_lower[wp1], ub=col_upper[wp1], cost=cost[wp1]
            )
            builder.add_vars(
                d_priv, lb=col_lower[wn1], ub=col_upper[wn1], cost=cost[wn1]
            )
            builder.add_vars(
                1, lb=col_lower[bias1], ub=col_upper[bias1], cost=cost[bias1]
            )

            row_pos = 0
            # left bin constraints: X w - b_s[bin] <= -1 + priv_function(0)
            for left_bin in range(0, n_bins - 1):
                indices = np.where(y == get_original_bin_name[left_bin])[0]
                if indices.size == 0:
                    continue  # pragma: no cover
                rows = builder.add_rows(
                    indices.size,
                    lower=-INF,
                    upper=row_upper[row_pos : row_pos + indices.size],
                )
                row_pos += indices.size
                builder.add_dense(rows, X[indices], wp)
                builder.add_dense(rows, -X[indices], wn)
                builder.add_entries(rows, b_s[left_bin], -1.0)
                builder.add_dense(rows, -X_priv[indices], wp0)
                builder.add_dense(rows, X_priv[indices], wn0)
                builder.add_entries(rows, bias0, -1.0)

                rows_p = builder.add_rows(
                    indices.size,
                    lower=-INF,
                    upper=row_upper[row_pos : row_pos + indices.size],
                )
                row_pos += indices.size
                builder.add_dense(rows_p, -X_priv[indices], wp0)
                builder.add_dense(rows_p, X_priv[indices], wn0)
                builder.add_entries(rows_p, bias0, -1.0)

            for right_bin in range(1, n_bins):
                indices = np.where(y == get_original_bin_name[right_bin])[0]
                if indices.size == 0:
                    continue  # pragma: no cover
                rows = builder.add_rows(
                    indices.size,
                    lower=-INF,
                    upper=row_upper[row_pos : row_pos + indices.size],
                )
                row_pos += indices.size
                builder.add_dense(rows, -X[indices], wp)
                builder.add_dense(rows, X[indices], wn)
                builder.add_entries(rows, b_s[right_bin - 1], 1.0)
                builder.add_dense(rows, -X_priv[indices], wp1)
                builder.add_dense(rows, X_priv[indices], wn1)
                builder.add_entries(rows, bias1, -1.0)

                rows_p = builder.add_rows(
                    indices.size,
                    lower=-INF,
                    upper=row_upper[row_pos : row_pos + indices.size],
                )
                row_pos += indices.size
                builder.add_dense(rows_p, -X_priv[indices], wp1)
                builder.add_dense(rows_p, X_priv[indices], wn1)
                builder.add_entries(rows_p, bias1, -1.0)

            for i_boundary in range(0, n_boundaries - 1):
                row = builder.add_rows(
                    1,
                    lower=-INF,
                    upper=row_upper[row_pos : row_pos + 1],
                )[0]
                row_pos += 1
                builder.add_entries(row, b_s[i_boundary], 1.0)
                builder.add_entries(row, b_s[i_boundary + 1], -1.0)
            return builder.build()

        cache_key = baseline_key(
            "LUPI_OrdinalRegression_SVM",
            X,
            X_priv,
            y,
            extra=(d_priv, n_bins),
        )
        result = solve_cached_model(
            cache_key, build, cost, col_lower, col_upper, row_lower, row_upper
        )
        if not result.optimal:
            raise ValueError(f"Baseline LUPI ordinal LP failed: {result.status}")
        assert result.x is not None
        x = result.x

        w = x[wp] - x[wn]
        b_s_val = x[b_s]
        w_priv = np.column_stack([x[wp0] - x[wn0], x[wp1] - x[wn1]])
        d_priv_val = np.array([x[bias0], x[bias1]])

        self.model_state = {
            "w": w,
            "b_s": b_s_val,
            "w_priv": w_priv,
            "d_priv": d_priv_val,
            "lupi_features": lupi_features,
            "bin_boundaries": n_boundaries,
        }

        loss_val = 0.0
        for left_bin in range(0, n_bins - 1):
            indices = np.where(y == get_original_bin_name[left_bin])[0]
            pv = X_priv[indices] @ w_priv[:, 0] + d_priv_val[0]
            loss_val += float(np.sum(pv))
        for right_bin in range(1, n_bins):
            indices = np.where(y == get_original_bin_name[right_bin])[0]
            pv = X_priv[indices] @ w_priv[:, 1] + d_priv_val[1]
            loss_val += float(np.sum(pv))

        w_l1 = float(np.linalg.norm(w, ord=1))
        w_priv_l1 = float(
            np.linalg.norm(w_priv[:, 0], ord=1) + np.linalg.norm(w_priv[:, 1], ord=1)
        )
        self.constraints = {
            "loss": loss_val,
            "w_l1": w_l1,
            "w_priv_l1": w_priv_l1,
        }
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:

        X, _ = split_dataset(X, cast(int, self.lupi_features))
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

        X, y = check_X_y(X, y)

        prediction = self.predict(X)
        score = ordinal_scores(y, prediction, error_type, return_error=return_error)

        return score

    def make_scorer(self) -> Tuple[Any, str]:
        # Use multiple scores for ordinal regression
        mze = make_scorer(ordinal_scores, error_type="mze")
        mae = make_scorer(ordinal_scores, error_type="mae")
        mmae = make_scorer(ordinal_scores, error_type="mmae")
        scorer = {"mze": mze, "mae": mae, "mmae": mmae}
        return scorer, "mmae"


def get_bin_mapping(y: Any) -> Tuple[Dict[Any, Any], int]:
    """
    Get ordered unique classes and corresponding mapping from old names
    Parameters
    ----------
    y: array of discrete values (int, str)

    Returns

    -------

    """
    classes_ = np.unique(y)
    original_bins = sorted(classes_)
    n_bins = len(original_bins)
    bins = np.arange(n_bins)
    get_old_bin = dict(zip(bins, original_bins))
    return get_old_bin, n_bins


class LUPI_OrdinalRegression_Relevance_Bound(
    LUPI_Relevance_CVXProblem, OrdinalRegression_Relevance_Bound
):
    init_w_l1: float
    init_w_priv_l1: float
    init_loss: float
    scaling_lupi_w: float
    n_bins: int
    n_boundaries: int
    get_original_bin_name: Dict[Any, Any]

    @classmethod
    def generate_lower_bound_problem(
        cls,
        best_hyperparameters: Dict[str, Any],
        init_constraints: Dict[str, float],
        best_model_state: Any,
        data: Tuple[np.ndarray, np.ndarray],
        di: int,
        preset_model: Optional[Dict[int, Any]],
        probeID: int = -1,
    ) -> Iterator[Relevance_CVXProblem]:
        is_priv = is_lupi_feature(
            di, data, best_model_state
        )  # Is it a lupi feature where we need additional candidate problems?

        if not is_priv:
            yield from super().generate_lower_bound_problem(
                best_hyperparameters,
                init_constraints,
                best_model_state,
                data,
                di,
                preset_model,
                probeID=probeID,
            )
        else:
            for sign in [1, -1]:
                problem = cls(
                    di,
                    data,
                    best_hyperparameters,
                    init_constraints,
                    preset_model=preset_model,
                    best_model_state=best_model_state,
                    probeID=probeID,
                )
                problem.init_objective_LB(sign=sign)
                problem.isLowerBound = True
                yield problem

    @classmethod
    def generate_upper_bound_problem(
        cls,
        best_hyperparameters: Dict[str, Any],
        init_constraints: Dict[str, float],
        best_model_state: Any,
        data: Tuple[np.ndarray, np.ndarray],
        di: int,
        preset_model: Optional[Dict[int, Any]],
        probeID: int = -1,
    ) -> Iterator[Relevance_CVXProblem]:
        is_priv = is_lupi_feature(
            di, data, best_model_state
        )  # Is it a lupi feature where we need additional candidate problems?

        if not is_priv:
            yield from super().generate_upper_bound_problem(
                best_hyperparameters,
                init_constraints,
                best_model_state,
                data,
                di,
                preset_model,
                probeID=probeID,
            )
        else:
            for sign, pos in product([1, -1], [0, 1]):
                problem = cls(
                    di,
                    data,
                    best_hyperparameters,
                    init_constraints,
                    preset_model=preset_model,
                    best_model_state=best_model_state,
                    probeID=probeID,
                )
                problem.init_objective_UB(sign=sign, pos=pos)
                yield problem

    @classmethod
    def aggregate_min_candidates(
        cls, min_problems_candidates: List[Relevance_CVXProblem]
    ) -> float:
        vals = [candidate.solved_relevance for candidate in min_problems_candidates]
        # We take the max of mins because we need the necessary contribution over all functions
        min_value = max(vals)
        return min_value

    def _init_objective_LB_LUPI(
        self,
        sign: Optional[int] = None,
        bin_index: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        pass

    def _init_objective_UB_LUPI(
        self,
        sign: Optional[int] = None,
        pos: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        pass

    def _init_constraints(
        self, parameters: Dict[str, Any], init_model_constraints: Dict[str, float]
    ) -> None:
        self.init_w_l1 = float(init_model_constraints["w_l1"])
        self.init_w_priv_l1 = float(init_model_constraints["w_priv_l1"])
        self.init_loss = float(init_model_constraints["loss"])
        self.scaling_lupi_w = float(parameters["scaling_lupi_w"])
        self.get_original_bin_name, self.n_bins = get_bin_mapping(self.y)
        self.n_boundaries = self.n_bins - 1

    def _lp_extra_key(self) -> Tuple[int]:
        return (self.n_bins,)

    def _build_base_lp(self) -> Tuple[LPModel, Dict[str, Any]]:
        _, d, d_priv = self.n, self.d, self.d_priv
        X = self.X.astype(float)
        X_priv = self.X_priv.astype(float)
        y = self.y
        n_bins = self.n_bins
        n_boundaries = self.n_boundaries
        get_original_bin_name = self.get_original_bin_name

        builder = LPBuilder()
        wp = builder.add_vars(d, lb=0.0, ub=INF)
        wn = builder.add_vars(d, lb=0.0, ub=INF)
        b_s = builder.add_vars(n_boundaries, lb=-INF, ub=INF)
        wp0 = builder.add_vars(d_priv, lb=0.0, ub=INF)
        wn0 = builder.add_vars(d_priv, lb=0.0, ub=INF)
        bias0 = builder.add_vars(1, lb=-INF, ub=INF)[0]
        wp1 = builder.add_vars(d_priv, lb=0.0, ub=INF)
        wn1 = builder.add_vars(d_priv, lb=0.0, ub=INF)
        bias1 = builder.add_vars(1, lb=-INF, ub=INF)[0]

        for left_bin in range(0, n_bins - 1):
            indices = np.where(y == get_original_bin_name[left_bin])[0]
            if indices.size == 0:
                continue  # pragma: no cover
            rows = builder.add_rows(indices.size, lower=-INF, upper=-1.0)
            builder.add_dense(rows, X[indices], wp)
            builder.add_dense(rows, -X[indices], wn)
            builder.add_entries(rows, b_s[left_bin], -1.0)
            builder.add_dense(rows, -X_priv[indices], wp0)
            builder.add_dense(rows, X_priv[indices], wn0)
            builder.add_entries(rows, bias0, -1.0)

            rows_p = builder.add_rows(indices.size, lower=-INF, upper=0.0)
            builder.add_dense(rows_p, -X_priv[indices], wp0)
            builder.add_dense(rows_p, X_priv[indices], wn0)
            builder.add_entries(rows_p, bias0, -1.0)

        for right_bin in range(1, n_bins):
            indices = np.where(y == get_original_bin_name[right_bin])[0]
            if indices.size == 0:
                continue  # pragma: no cover
            rows = builder.add_rows(indices.size, lower=-INF, upper=-1.0)
            builder.add_dense(rows, -X[indices], wp)
            builder.add_dense(rows, X[indices], wn)
            builder.add_entries(rows, b_s[right_bin - 1], 1.0)
            builder.add_dense(rows, -X_priv[indices], wp1)
            builder.add_dense(rows, X_priv[indices], wn1)
            builder.add_entries(rows, bias1, -1.0)

            rows_p = builder.add_rows(indices.size, lower=-INF, upper=0.0)
            builder.add_dense(rows_p, -X_priv[indices], wp1)
            builder.add_dense(rows_p, X_priv[indices], wn1)
            builder.add_entries(rows_p, bias1, -1.0)

        for i_boundary in range(0, n_boundaries - 1):
            row = builder.add_rows(1, lower=-INF, upper=0.0)[0]
            builder.add_entries(row, b_s[i_boundary], 1.0)
            builder.add_entries(row, b_s[i_boundary + 1], -1.0)

        # loss <= init_loss
        idx0_parts: List[np.ndarray] = []
        for left_bin in range(0, n_bins - 1):
            idx0_parts.append(np.where(y == get_original_bin_name[left_bin])[0])
        idx1_parts: List[np.ndarray] = []
        for right_bin in range(1, n_bins):
            idx1_parts.append(np.where(y == get_original_bin_name[right_bin])[0])
        idx0 = np.concatenate(idx0_parts) if idx0_parts else np.empty(0, int)
        idx1 = np.concatenate(idx1_parts) if idx1_parts else np.empty(0, int)
        colsum0 = X_priv[idx0].sum(axis=0) if idx0.size else np.zeros(d_priv)
        colsum1 = X_priv[idx1].sum(axis=0) if idx1.size else np.zeros(d_priv)

        row_loss = builder.add_rows(1, lower=-INF, upper=self.init_loss)[0]
        builder.add_entries(row_loss, wp0, colsum0)
        builder.add_entries(row_loss, wn0, -colsum0)
        builder.add_entries(row_loss, bias0, float(idx0.size))
        builder.add_entries(row_loss, wp1, colsum1)
        builder.add_entries(row_loss, wn1, -colsum1)
        builder.add_entries(row_loss, bias1, float(idx1.size))

        row_norm = builder.add_rows(
            1,
            lower=-INF,
            upper=self.init_w_l1 + self.scaling_lupi_w * self.init_w_priv_l1,
        )[0]
        builder.add_entries(row_norm, np.concatenate([wp, wn]), 1.0)
        builder.add_entries(
            row_norm,
            np.concatenate([wp0, wn0, wp1, wn1]),
            self.scaling_lupi_w,
        )

        add_preset_rows(builder, self._active_presets, wp, wn)

        meta = {
            "wp": wp,
            "wn": wn,
            "wp0": wp0,
            "wn0": wn0,
            "wp1": wp1,
            "wn1": wn1,
        }
        return builder.build(), meta

    def _solve_request(self, session: RelevanceSession, meta: Dict[str, Any]) -> None:
        if not self.isPriv:
            k = self.current_feature
            pos_col = int(meta["wp"][k])
            neg_col = int(meta["wn"][k])
            var_key = (pos_col, neg_col)
            if self._mode == "LB":
                solved, value = self._solve_scalar_lb(
                    session, var_key, pos_col, neg_col
                )
            else:
                solved, value = self._solve_scalar_ub(
                    session, var_key, pos_col, neg_col, self._sign
                )
            self._set_solved(solved, value)
            return

        k = self.lupi_index
        c0_pos = int(meta["wp0"][k])
        c0_neg = int(meta["wn0"][k])
        c1_pos = int(meta["wp1"][k])
        c1_neg = int(meta["wn1"][k])

        if self._mode == "LB":
            sign = self._sign if self._sign is not None else 1
            cache_key = ("joint_lb_lupiord", k, int(sign))
            if cache_key in session.cache:
                solved, value = session.cache[cache_key]
            else:
                expressions = [
                    [(c0_pos, float(sign)), (c0_neg, -float(sign))],
                    [(c1_pos, float(sign)), (c1_neg, -float(sign))],
                ]
                solved, value = solve_min_t_ge(session.model, expressions)
                session.store_cached(cache_key, (solved, value))
            self._set_solved(solved, value)
            return

        if self._pos:
            pos_col, neg_col = c1_pos, c1_neg
        else:
            pos_col, neg_col = c0_pos, c0_neg
        var_key = (pos_col, neg_col)
        solved, value = self._solve_scalar_ub(
            session, var_key, pos_col, neg_col, self._sign
        )
        self._set_solved(solved, value)
