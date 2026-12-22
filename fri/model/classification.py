from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
from scipy import sparse
from sklearn import preprocessing
from sklearn.metrics import classification_report
from sklearn.utils import check_X_y
from sklearn.utils.multiclass import unique_labels

from fri.fastlp import (
    INF,
    LPModel,
    RelevanceSession,
    baseline_key,
    build_lp_with_presets,
    solve_cached_model,
)
from fri.model.base_cvxproblem import Relevance_CVXProblem
from fri.model.base_initmodel import InitModel
from fri.utils import encode_labels_minus_one, weighted_f1_score

from .base_type import ProblemType


class Classification(ProblemType):
    """
    Classification problem type for FRI.
    """

    @classmethod
    def parameters(cls) -> List[str]:
        """
        Get parameters for classification.
        """
        return ["C"]

    @property
    def get_initmodel_template(cls) -> Type[Classification_SVM]:
        """
        Get initial model template.
        """
        return Classification_SVM

    @property
    def get_cvxproblem_template(cls) -> Type[Classification_Relevance_Bound]:
        """
        Get CVX problem template.
        """
        return Classification_Relevance_Bound

    def relax_factors(cls) -> List[str]:
        """
        Get relaxation factors.
        """
        return ["loss_slack", "w_l1_slack"]

    def preprocessing(
        self, data: Any, lupi_features: Optional[int] = None, **kwargs: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess data for classification.
        """
        X, y = data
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


class Classification_SVM(InitModel):
    """
    SVM classification model.
    """

    def __init__(self, C: float = 1) -> None:
        """
        Initialize SVM classifier.
        """
        super().__init__()
        self.C: float = C

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> Classification_SVM:
        """
        Fit the SVM model via the (much smaller) LP dual.

        Primal: min ||w||_1 + C sum(slack) s.t. y_i (x_i w + b) + slack_i >= 1
        Dual:   max sum(alpha) s.t. |X^T(alpha*y)|_inf <= 1,
                sum(alpha*y) = 0, 0 <= alpha <= C
        """
        n, d = X.shape
        C = float(self.C)
        y = np.asarray(y, dtype=float)

        cost = -np.ones(n, dtype=float)
        col_lower = np.zeros(n, dtype=float)
        col_upper = np.full(n, C, dtype=float)
        row_lower = np.concatenate([np.full(2 * d, -INF, dtype=float), [0.0]])
        row_upper = np.concatenate([np.ones(2 * d, dtype=float), [0.0]])

        def build() -> LPModel:
            yX = X * y[:, None]
            rows_base = np.arange(2 * d + 1, dtype=np.int32)
            vals = np.empty((n, 2 * d + 1), dtype=float)
            vals[:, :d] = yX
            vals[:, d : 2 * d] = -yX
            vals[:, 2 * d] = y
            indptr = np.arange(0, n * (2 * d + 1) + 1, 2 * d + 1, dtype=np.int32)
            index = np.tile(rows_base, n)
            a_matrix = sparse.csc_matrix(
                (vals.ravel(), index, indptr), shape=(2 * d + 1, n)
            )
            return LPModel(
                n, 2 * d + 1, cost, col_lower, col_upper, row_lower, row_upper, a_matrix
            )

        cache_key = baseline_key("Classification_SVM", X, y)
        result = solve_cached_model(
            cache_key, build, cost, col_lower, col_upper, row_lower, row_upper
        )
        if not result.optimal:
            raise ValueError(f"Baseline classification LP failed: {result.status}")

        assert result.row_dual is not None
        rd = result.row_dual
        w = rd[d : 2 * d] - rd[:d]
        b = -rd[2 * d]

        slack = np.maximum(0.0, 1.0 - y * (X @ w + b))
        self.model_state = {"w": w, "b": float(b), "slack": slack}

        loss = float(np.sum(slack))
        w_l1 = float(np.linalg.norm(w, ord=1))
        self.constraints = {"loss": loss, "w_l1": w_l1}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        """
        w = self.model_state["w"]
        b = self.model_state["b"]
        y = np.dot(X, w) + b >= 0
        y = y.astype(int)
        y[y == 0] = -1
        return y

    def score(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> Any:
        """
        Compute classification score.
        """
        prediction = self.predict(X)

        # Negative class is set to -1 for decision surface
        y = encode_labels_minus_one(y)

        # Using weighted f1 score to have a stable score for imbalanced datasets
        score = weighted_f1_score(y, prediction)
        if "verbose" in kwargs:
            return classification_report(y, prediction)
        return score


class Classification_Relevance_Bound(Relevance_CVXProblem):
    """
    Classification relevance bound problem.
    """

    l1_w: float
    init_loss: float
    C: float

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

    def _build_base_lp(self) -> Tuple[LPModel, Dict[str, Any]]:
        n, d = self.n, self.d
        X = self.X.astype(float)
        y = self.y.astype(float)
        C = self.C

        nrow = n + 2
        ncol = 2 * d + 1 + n
        wp = np.arange(0, d, dtype=np.int64)
        wn = np.arange(d, 2 * d, dtype=np.int64)
        bias_col = 2 * d
        slack_col = 2 * d + 1

        yX = X * y[:, None]
        # wp and wn columns: n distance rows + l1 row
        w_vals = np.empty((2 * d, n + 1), dtype=float)
        w_vals[:d, :n] = (-yX).T
        w_vals[d:, :n] = yX.T
        w_vals[:, n] = 1.0
        w_idx = np.empty((2 * d, n + 1), dtype=np.int32)
        w_idx[:, :n] = np.arange(n, dtype=np.int32)[None, :]
        w_idx[:, n] = n + 1  # l1 row

        bias_idx = np.arange(n, dtype=np.int32)
        bias_vals = -y

        slack_idx = np.empty((n, 2), dtype=np.int32)
        slack_idx[:, 0] = np.arange(n, dtype=np.int32)
        slack_idx[:, 1] = n  # loss row
        slack_vals = np.empty((n, 2), dtype=float)
        slack_vals[:, 0] = -1.0
        slack_vals[:, 1] = C

        counts = np.empty(ncol, dtype=np.int32)
        counts[: 2 * d] = n + 1
        counts[bias_col] = n
        counts[slack_col:] = 2
        indptr = np.empty(ncol + 1, dtype=np.int32)
        indptr[0] = 0
        indptr[1:] = np.cumsum(counts, dtype=np.int32)

        indices = np.concatenate([w_idx.ravel(), bias_idx, slack_idx.ravel()])
        values = np.concatenate([w_vals.ravel(), bias_vals, slack_vals.ravel()])

        row_lower = np.full(nrow, -INF, dtype=float)
        row_upper = np.empty(nrow, dtype=float)
        row_upper[:n] = -1.0
        row_upper[n] = C * self.init_loss
        row_upper[n + 1] = self.l1_w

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
