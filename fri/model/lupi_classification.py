from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type, cast

import numpy as np
from sklearn import preprocessing
from sklearn.metrics import classification_report
from sklearn.utils import check_X_y
from sklearn.utils.multiclass import unique_labels

from fri.fastlp import (
    INF,
    LPBuilder,
    LPModel,
    RelevanceSession,
    baseline_key,
    build_lp_with_presets,
    solve_cached_model,
)
from fri.utils import encode_labels_minus_one, weighted_f1_score

from .base_initmodel import InitModel
from .base_lupi import LUPI_Relevance_CVXProblem, split_dataset
from .base_type import ProblemType
from .classification import Classification_Relevance_Bound


class LUPI_Classification(ProblemType):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._lupi_features: Optional[int] = None

    @property
    def lupi_features(self) -> Optional[int]:
        return self._lupi_features

    @classmethod
    def parameters(cls) -> List[str]:
        return ["C", "scaling_lupi_w", "scaling_lupi_loss"]

    @property
    def get_initmodel_template(cls) -> Type[LUPI_Classification_SVM]:
        return LUPI_Classification_SVM

    @property
    def get_cvxproblem_template(cls) -> Type[LUPI_Classification_Relevance_Bound]:
        return LUPI_Classification_Relevance_Bound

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

        # Store the classes seen during fit
        classes_ = unique_labels(y)

        if len(classes_) > 2:
            raise ValueError("Only binary class data supported")

        # Negative class is set to -1 for decision surface
        y = preprocessing.LabelEncoder().fit_transform(y)
        y[y == 0] = -1

        return X, y


class LUPI_Classification_SVM(InitModel):
    HYPERPARAMETER: ClassVar[Any] = ["C", "scaling_lupi_w", "scaling_lupi_loss"]

    def __init__(
        self,
        C: float = 1,
        scaling_lupi_w: float = 1,
        scaling_lupi_loss: float = 1,
        lupi_features: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.lupi_features = lupi_features
        self.scaling_lupi_loss = scaling_lupi_loss
        self.scaling_lupi_w = scaling_lupi_w
        self.C = C

    def fit(
        self,
        X_combined: np.ndarray,
        y: np.ndarray,
        /,
        lupi_features: Optional[int] = None,
        **kwargs: Any,
    ) -> LUPI_Classification_SVM:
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
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        d_priv = int(lupi_features)

        # Get parameters from CV model without any feature contstraints
        C = float(self.C)
        scaling_lupi_w = float(self.scaling_lupi_w)
        scaling_lupi_loss = float(self.scaling_lupi_loss)

        priv_colsum = C * scaling_lupi_loss * X_priv.sum(axis=0)

        wp = np.arange(0, d, dtype=np.int64)
        wn = np.arange(d, 2 * d, dtype=np.int64)
        wpp = np.arange(2 * d, 2 * d + d_priv, dtype=np.int64)
        wpn = np.arange(2 * d + d_priv, 2 * d + 2 * d_priv, dtype=np.int64)
        bias = int(2 * d + 2 * d_priv)
        b_priv = bias + 1
        slack = np.arange(b_priv + 1, b_priv + 1 + n, dtype=np.int64)
        ncol = b_priv + 1 + n

        cost = np.zeros(ncol, dtype=float)
        cost[wp] = 0.5
        cost[wn] = 0.5
        cost[wpp] = priv_colsum + 0.5 * scaling_lupi_w
        cost[wpn] = -priv_colsum + 0.5 * scaling_lupi_w
        cost[b_priv] = C * scaling_lupi_loss * n
        cost[slack] = C

        col_lower = np.zeros(ncol, dtype=float)
        col_lower[bias] = -INF
        col_lower[b_priv] = -INF
        col_upper = np.full(ncol, INF, dtype=float)
        row_lower = np.full(2 * n, -INF, dtype=float)
        row_upper = np.concatenate(
            [np.full(n, -1.0, dtype=float), np.zeros(n, dtype=float)]
        )

        def build() -> LPModel:
            builder = LPBuilder()
            builder.add_vars(d, lb=col_lower[wp], ub=col_upper[wp], cost=cost[wp])
            builder.add_vars(d, lb=col_lower[wn], ub=col_upper[wn], cost=cost[wn])
            builder.add_vars(
                d_priv, lb=col_lower[wpp], ub=col_upper[wpp], cost=cost[wpp]
            )
            builder.add_vars(
                d_priv, lb=col_lower[wpn], ub=col_upper[wpn], cost=cost[wpn]
            )
            builder.add_vars(1, lb=col_lower[bias], ub=col_upper[bias], cost=cost[bias])
            builder.add_vars(
                1, lb=col_lower[b_priv], ub=col_upper[b_priv], cost=cost[b_priv]
            )
            builder.add_vars(
                n, lb=col_lower[slack], ub=col_upper[slack], cost=cost[slack]
            )

            yX = X * y[:, None]
            yXp = X_priv * y[:, None]

            rows = builder.add_rows(n, lower=-INF, upper=-1.0)
            builder.add_dense(rows, -yX, wp)
            builder.add_dense(rows, yX, wn)
            builder.add_dense(rows, -yXp, wpp)
            builder.add_dense(rows, yXp, wpn)
            builder.add_entries(rows, bias, -y)
            builder.add_entries(rows, b_priv, -y)
            builder.add_entries(rows, slack, -1.0)

            rows_priv = builder.add_rows(n, lower=-INF, upper=0.0)
            builder.add_dense(rows_priv, -X_priv, wpp)
            builder.add_dense(rows_priv, X_priv, wpn)
            builder.add_entries(rows_priv, b_priv, -1.0)
            return builder.build()

        cache_key = baseline_key(
            "LUPI_Classification_SVM", X, X_priv, y, extra=(d_priv,)
        )
        result = solve_cached_model(
            cache_key, build, cost, col_lower, col_upper, row_lower, row_upper
        )
        if not result.optimal:
            raise ValueError(f"Baseline LUPI classification LP failed: {result.status}")
        assert result.x is not None
        x = result.x

        w = x[wp] - x[wn]
        w_priv = x[wpp] - x[wpn]
        b = float(x[bias])
        b_priv_val = float(x[b_priv])
        slack_val = x[slack]

        self.model_state = {
            "w": w,
            "w_priv": w_priv,
            "b": b,
            "b_priv": b_priv_val,
            "lupi_features": lupi_features,
        }

        priv_function = X_priv @ w_priv + b_priv_val
        loss = float(scaling_lupi_loss * np.sum(priv_function) + np.sum(slack_val))
        w_l1 = float(np.linalg.norm(w, ord=1))
        w_priv_l1 = float(np.linalg.norm(w_priv, ord=1))
        self.constraints = {"loss": loss, "w_l1": w_l1, "w_priv_l1": w_priv_l1}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X, _ = split_dataset(X, cast(int, self.lupi_features))
        w = self.model_state["w"]
        b = self.model_state["b"]

        # Simple hyperplane classification rule
        f = np.dot(X, w) + b
        y = f >= 0
        y = y.astype(int)

        # Format binary as signed unit vector
        y[y == 0] = -1

        return y

    def score(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> Any:
        prediction = self.predict(X)

        # Negative class is set to -1 for decision surface
        y = encode_labels_minus_one(y)

        # Using weighted f1 score to have a stable score for imbalanced datasets
        score = weighted_f1_score(y, prediction)
        if "verbose" in kwargs:
            return classification_report(y, prediction)
        return score


class LUPI_Classification_Relevance_Bound(
    LUPI_Relevance_CVXProblem, Classification_Relevance_Bound
):
    l1_w: float
    l1_priv_w: float
    init_loss: float

    def _init_objective_UB_LUPI(self, **kwargs: Any) -> None:
        pass

    def _init_objective_LB_LUPI(self, **kwargs: Any) -> None:
        pass

    def _init_constraints(
        self, parameters: Dict[str, Any], init_model_constraints: Dict[str, float]
    ) -> None:
        self.l1_w = float(init_model_constraints["w_l1"])
        self.l1_priv_w = float(init_model_constraints["w_priv_l1"])
        self.init_loss = float(init_model_constraints["loss"])

    def _build_base_lp(self) -> Tuple[LPModel, Dict[str, Any]]:
        n, d, d_priv = self.n, self.d, self.d_priv
        X = self.X.astype(float)
        X_priv = self.X_priv.astype(float)
        y = self.y.astype(float)

        nrow = 2 * n + 2
        ncol = 2 * d + 2 * d_priv + 2 + n
        wp = np.arange(0, d, dtype=np.int64)
        wn = np.arange(d, 2 * d, dtype=np.int64)
        wpp = np.arange(2 * d, 2 * d + d_priv, dtype=np.int64)
        wpn = np.arange(2 * d + d_priv, 2 * d + 2 * d_priv, dtype=np.int64)
        bias_col = 2 * d + 2 * d_priv
        b_priv_col = bias_col + 1
        slack_col = b_priv_col + 1

        yX = X * y[:, None]
        yXp = X_priv * y[:, None]
        colsum = X_priv.sum(axis=0)

        w_vals = np.empty((2 * d, n + 1), dtype=float)
        w_vals[:d, :n] = (-yX).T
        w_vals[d:, :n] = yX.T
        w_vals[:, n] = 1.0
        w_idx = np.empty((2 * d, n + 1), dtype=np.int32)
        w_idx[:, :n] = np.arange(n, dtype=np.int32)[None, :]
        w_idx[:, n] = 2 * n + 1  # l1 row

        wp_vals = np.empty((2 * d_priv, 2 * n + 2), dtype=float)
        wp_vals[:d_priv, :n] = (-yXp).T
        wp_vals[:d_priv, n : 2 * n] = (-X_priv).T
        wp_vals[:d_priv, 2 * n] = colsum
        wp_vals[:d_priv, 2 * n + 1] = 1.0
        wp_vals[d_priv:, :n] = yXp.T
        wp_vals[d_priv:, n : 2 * n] = X_priv.T
        wp_vals[d_priv:, 2 * n] = -colsum
        wp_vals[d_priv:, 2 * n + 1] = 1.0
        wp_idx = np.broadcast_to(
            np.arange(2 * n + 2, dtype=np.int32)[None, :],
            (2 * d_priv, 2 * n + 2),
        )

        bias_idx = np.arange(n, dtype=np.int32)
        bias_vals = -y

        b_priv_idx = np.arange(2 * n + 1, dtype=np.int32)
        b_priv_vals = np.concatenate([-y, -np.ones(n, dtype=float), [float(n)]])

        slack_idx = np.empty((n, 2), dtype=np.int32)
        slack_idx[:, 0] = np.arange(n, dtype=np.int32)
        slack_idx[:, 1] = 2 * n  # loss row
        slack_vals = np.empty((n, 2), dtype=float)
        slack_vals[:, 0] = -1.0
        slack_vals[:, 1] = 1.0

        counts = np.empty(ncol, dtype=np.int32)
        counts[: 2 * d] = n + 1
        counts[2 * d : 2 * d + 2 * d_priv] = 2 * n + 2
        counts[bias_col] = n
        counts[b_priv_col] = 2 * n + 1
        counts[slack_col:] = 2
        indptr = np.empty(ncol + 1, dtype=np.int32)
        indptr[0] = 0
        indptr[1:] = np.cumsum(counts, dtype=np.int32)

        indices = np.concatenate(
            [
                w_idx.ravel(),
                wp_idx.ravel(),
                bias_idx,
                b_priv_idx,
                slack_idx.ravel(),
            ]
        )
        values = np.concatenate(
            [
                w_vals.ravel(),
                wp_vals.ravel(),
                bias_vals,
                b_priv_vals,
                slack_vals.ravel(),
            ]
        )

        row_lower = np.full(nrow, -INF, dtype=float)
        row_upper = np.empty(nrow, dtype=float)
        row_upper[:n] = -1.0
        row_upper[n : 2 * n] = 0.0
        row_upper[2 * n] = self.init_loss
        row_upper[2 * n + 1] = self.l1_w + self.l1_priv_w

        cost = np.zeros(ncol, dtype=float)
        col_lower = np.zeros(ncol, dtype=float)
        col_lower[bias_col] = -INF
        col_lower[b_priv_col] = -INF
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
        meta = {"wp": wp, "wn": wn, "wpp": wpp, "wpn": wpn}
        return lp_model, meta

    def _solve_request(self, session: RelevanceSession, meta: Dict[str, Any]) -> None:
        if self.isPriv:
            k = self.lupi_index
            pos_col = int(meta["wpp"][k])
            neg_col = int(meta["wpn"][k])
        else:
            k = self.current_feature
            pos_col = int(meta["wp"][k])
            neg_col = int(meta["wn"][k])
        var_key = (pos_col, neg_col)
        if self._mode == "LB":
            solved, value = self._solve_scalar_lb(session, var_key, pos_col, neg_col)
        else:
            solved, value = self._solve_scalar_ub(
                session, var_key, pos_col, neg_col, self._sign
            )
        self._set_solved(solved, value)
