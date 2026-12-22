from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type

import numpy as np
from scipy import sparse
from sklearn.utils import check_X_y

from fri.fastlp import (
    INF,
    LPModel,
    RelevanceSession,
    baseline_key,
    build_lp_with_presets,
    solve_cached_model,
)
from fri.utils import r2_score_fast

from .base_cvxproblem import Relevance_CVXProblem
from .base_initmodel import InitModel
from .base_type import ProblemType


class Regression(ProblemType):
    """
    Regression problem type for FRI.
    """

    @classmethod
    def parameters(cls) -> List[str]:
        """
        Get parameters for regression.
        """
        return ["C", "epsilon"]

    @property
    def get_initmodel_template(cls) -> Type[Regression_SVR]:
        """
        Get initial model template.
        """
        return Regression_SVR

    @property
    def get_cvxproblem_template(cls) -> Type[Regression_Relevance_Bound]:
        """
        Get CVX problem template.
        """
        return Regression_Relevance_Bound

    def relax_factors(cls) -> List[str]:
        """
        Get relaxation factors.
        """
        return ["loss_slack", "w_l1_slack"]

    def preprocessing(
        self, data: Any, lupi_features: Optional[int] = None, **kwargs: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess data for regression.
        """
        X, y = data

        # Check that X and y have correct shape
        X, y = check_X_y(X, y)

        return X, y


class Regression_SVR(InitModel):
    """
    SVR regression model.
    """

    HYPERPARAMETER: ClassVar[Any] = ["C", "epsilon"]

    def __init__(self, C: float = 1, epsilon: float = 0.1) -> None:
        """
        Initialize SVR regressor.
        """
        super().__init__()
        self.epsilon: float = epsilon
        self.C: float = C

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> Regression_SVR:
        """
        Fit the SVR model via its LP dual.

        Primal: min ||w||_1 + C sum(slack)
                s.t. |y - (Xw + b)| <= epsilon + slack, slack >= 0

        With gamma = alpha+ - alpha-, the dual is
            max y^T gamma - epsilon sum(|gamma|)
            s.t. |X^T gamma|_inf <= 1, sum(gamma) = 0, |gamma_i| <= C.
        """
        n, d = X.shape
        C = float(self.C)
        epsilon = float(self.epsilon)
        y = np.asarray(y, dtype=float)

        X = np.asarray(X, dtype=float)
        cost = np.concatenate([epsilon - y, epsilon + y])
        col_lower = np.zeros(2 * n, dtype=float)
        col_upper = np.full(2 * n, C, dtype=float)
        row_lower = np.concatenate([np.full(2 * d, -INF, dtype=float), [0.0]])
        row_upper = np.concatenate([np.ones(2 * d, dtype=float), [0.0]])

        def build() -> LPModel:
            # Variables: gamma_plus (n), gamma_minus (n), gamma = gp - gm
            rows_base = np.arange(2 * d + 1, dtype=np.int32)
            vals_pos = np.empty((n, 2 * d + 1), dtype=float)
            vals_pos[:, :d] = X
            vals_pos[:, d : 2 * d] = -X
            vals_pos[:, 2 * d] = 1.0
            vals_neg = np.empty((n, 2 * d + 1), dtype=float)
            vals_neg[:, :d] = -X
            vals_neg[:, d : 2 * d] = X
            vals_neg[:, 2 * d] = -1.0
            vals = np.vstack([vals_pos, vals_neg])
            indptr = np.arange(0, 2 * n * (2 * d + 1) + 1, 2 * d + 1, dtype=np.int32)
            index = np.tile(rows_base, 2 * n)
            a_matrix = sparse.csc_matrix(
                (vals.ravel(), index, indptr), shape=(2 * d + 1, 2 * n)
            )
            return LPModel(
                2 * n,
                2 * d + 1,
                cost,
                col_lower,
                col_upper,
                row_lower,
                row_upper,
                a_matrix,
            )

        cache_key = baseline_key("Regression_SVR", X, y)
        result = solve_cached_model(
            cache_key, build, cost, col_lower, col_upper, row_lower, row_upper
        )
        if not result.optimal:
            raise ValueError(f"Baseline regression LP failed: {result.status}")

        assert result.row_dual is not None
        rd = result.row_dual
        w = rd[d : 2 * d] - rd[:d]
        b = -rd[2 * d]

        prediction = X @ w + b
        slack = np.maximum(0.0, np.abs(y - prediction) - epsilon)
        self.model_state = {"w": w, "b": float(b), "slack": slack}

        loss = float(np.sum(slack))
        w_l1 = float(np.linalg.norm(w, ord=1))
        self.constraints = {"loss": loss, "w_l1": w_l1}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values.
        """
        w = self.model_state["w"]
        b = self.model_state["b"]
        y = np.dot(X, w) + b
        return y

    def score(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> float:
        """
        Compute regression score.
        """
        prediction = self.predict(X)

        score = r2_score_fast(y, prediction)

        return score


class Regression_Relevance_Bound(Relevance_CVXProblem):
    """
    Regression relevance bound problem.
    """

    l1_w: float
    init_loss: float
    C: float
    epsilon: float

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
        """
        Initialize constraints.
        """
        self.l1_w = float(init_model_constraints["w_l1"])
        self.init_loss = float(init_model_constraints["loss"])
        self.C = float(parameters["C"])
        self.epsilon = float(parameters["epsilon"])

    def _build_base_lp(self) -> Tuple[LPModel, Dict[str, Any]]:
        n, d = self.n, self.d
        X = self.X.astype(float)
        y = self.y.astype(float)
        C = self.C

        nrow = 2 * n + 2
        ncol = 2 * d + 1 + n
        wp = np.arange(0, d, dtype=np.int64)
        wn = np.arange(d, 2 * d, dtype=np.int64)
        bias_col = 2 * d
        slack_col = 2 * d + 1

        w_vals = np.empty((2 * d, 2 * n + 1), dtype=float)
        w_vals[:d, :n] = -X.T
        w_vals[:d, n : 2 * n] = X.T
        w_vals[:d, 2 * n] = 1.0
        w_vals[d:, :n] = X.T
        w_vals[d:, n : 2 * n] = -X.T
        w_vals[d:, 2 * n] = 1.0
        w_idx = np.empty((2 * d, 2 * n + 1), dtype=np.int32)
        w_idx[:, : 2 * n] = np.arange(2 * n, dtype=np.int32)[None, :]
        w_idx[:, 2 * n] = 2 * n + 1  # l1 row

        bias_idx = np.arange(2 * n, dtype=np.int32)
        bias_vals = np.concatenate([-np.ones(n, dtype=float), np.ones(n, dtype=float)])

        slack_idx = np.empty((n, 3), dtype=np.int32)
        slack_idx[:, 0] = np.arange(n, dtype=np.int32)
        slack_idx[:, 1] = n + np.arange(n, dtype=np.int32)
        slack_idx[:, 2] = 2 * n  # loss row
        slack_vals = np.empty((n, 3), dtype=float)
        slack_vals[:, 0] = -1.0
        slack_vals[:, 1] = -1.0
        slack_vals[:, 2] = C

        counts = np.empty(ncol, dtype=np.int32)
        counts[: 2 * d] = 2 * n + 1
        counts[bias_col] = 2 * n
        counts[slack_col:] = 3
        indptr = np.empty(ncol + 1, dtype=np.int32)
        indptr[0] = 0
        indptr[1:] = np.cumsum(counts, dtype=np.int32)

        indices = np.concatenate([w_idx.ravel(), bias_idx, slack_idx.ravel()])
        values = np.concatenate([w_vals.ravel(), bias_vals, slack_vals.ravel()])

        row_lower = np.full(nrow, -INF, dtype=float)
        row_upper = np.empty(nrow, dtype=float)
        row_upper[:n] = self.epsilon - y
        row_upper[n : 2 * n] = self.epsilon + y
        row_upper[2 * n] = C * self.init_loss
        row_upper[2 * n + 1] = self.l1_w

        cost = np.zeros(ncol, dtype=float)
        col_lower = np.zeros(ncol, dtype=float)
        col_lower[bias_col] = -INF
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
