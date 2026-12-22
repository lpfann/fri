import numpy as np
from scipy import sparse
from sklearn.metrics import r2_score
from sklearn.utils import check_X_y

from fri.fastlp import (
    INF,
    LPBuilder,
    LPModel,
    add_preset_rows,
    solve_model,
)
from .base_cvxproblem import Relevance_CVXProblem
from .base_initmodel import InitModel
from .base_type import ProblemType


class Regression(ProblemType):
    """
    Regression problem type for FRI.
    """

    @classmethod
    def parameters(cls):
        """
        Get parameters for regression.
        """
        return ["C", "epsilon"]

    @property
    def get_initmodel_template(cls):
        """
        Get initial model template.
        """
        return Regression_SVR

    @property
    def get_cvxproblem_template(cls):
        """
        Get CVX problem template.
        """
        return Regression_Relevance_Bound

    def relax_factors(cls):
        """
        Get relaxation factors.
        """
        return ["loss_slack", "w_l1_slack"]

    def preprocessing(self, data, **kwargs):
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

    HYPERPARAMETER = ["C", "epsilon"]

    def __init__(self, C=1, epsilon=0.1):
        """
        Initialize SVR regressor.
        """
        super().__init__()
        self.epsilon = epsilon
        self.C = C

    def fit(self, X, y, **kwargs):
        """
        Fit the SVR model via its LP dual.

        Primal: min ||w||_1 + C sum(slack)
                s.t. |y - (Xw + b)| <= epsilon + slack, slack >= 0

        With gamma = alpha+ - alpha-, the dual is
            max y^T gamma - epsilon sum(|gamma|)
            s.t. |X^T gamma|_inf <= 1, sum(gamma) = 0, |gamma_i| <= C.
        """
        (n, d) = X.shape
        C = float(self.get_params()["C"])
        epsilon = float(self.get_params()["epsilon"])
        y = np.asarray(y, dtype=float)

        X = np.asarray(X, dtype=float)
        # Variables: gamma_plus (n), gamma_minus (n), gamma = gp - gm
        top = sparse.hstack(
            [
                sparse.csr_matrix(X.T),
                sparse.csr_matrix(-X.T),
            ],
            format="csr",
        )
        sum_row = sparse.csr_matrix(
            np.concatenate([np.ones(n), -np.ones(n)])[None, :]
        )
        a_matrix = sparse.vstack([top, -top, sum_row], format="csc")

        cost = np.concatenate([epsilon - y, epsilon + y])
        col_lower = np.zeros(2 * n, dtype=float)
        col_upper = np.full(2 * n, C, dtype=float)
        row_lower = np.concatenate(
            [np.full(2 * d, -INF, dtype=float), [0.0]]
        )
        row_upper = np.concatenate([np.ones(2 * d, dtype=float), [0.0]])
        model = LPModel(
            2 * n, 2 * d + 1, cost, col_lower, col_upper, row_lower, row_upper, a_matrix
        )
        result = solve_model(model)
        if not result.optimal:
            raise ValueError(f"Baseline regression LP failed: {result.status}")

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

    def predict(self, X):
        """
        Predict target values.
        """
        w = self.model_state["w"]
        b = self.model_state["b"]
        y = np.dot(X, w) + b
        return y

    def score(self, X, y, **kwargs):
        """
        Compute regression score.
        """
        prediction = self.predict(X)

        # Using weighted f1 score to have a stable score for imbalanced datasets
        score = r2_score(y, prediction)

        return score


class Regression_Relevance_Bound(Relevance_CVXProblem):
    """
    Regression relevance bound problem.
    """

    def init_objective_UB(self, sign=None, **kwargs):
        """
        Initialize upper bound objective.
        """
        self._mode = "UB"
        self._sign = sign

    def init_objective_LB(self, **kwargs):
        """
        Initialize lower bound objective.
        """
        self._mode = "LB"

    def _init_constraints(self, parameters, init_model_constraints):
        """
        Initialize constraints.
        """
        self.l1_w = float(init_model_constraints["w_l1"])
        self.init_loss = float(init_model_constraints["loss"])
        self.C = float(parameters["C"])
        self.epsilon = float(parameters["epsilon"])

    def _build_base_lp(self):
        n, d = self.n, self.d
        X = self.X.astype(float)
        y = self.y.astype(float)

        builder = LPBuilder()
        wp = builder.add_vars(d, lb=0.0, ub=INF)
        wn = builder.add_vars(d, lb=0.0, ub=INF)
        bias = builder.add_vars(1, lb=-INF, ub=INF)[0]
        slack = builder.add_vars(n, lb=0.0, ub=INF)

        # y - Xw - b <= epsilon + slack
        rows1 = builder.add_rows(n, lower=-INF, upper=self.epsilon - y)
        builder.add_dense(rows1, -X, wp)
        builder.add_dense(rows1, X, wn)
        builder.add_entries(rows1, bias, -1.0)
        builder.add_entries(rows1, slack, -1.0)

        # Xw + b - y <= epsilon + slack
        rows2 = builder.add_rows(n, lower=-INF, upper=self.epsilon + y)
        builder.add_dense(rows2, X, wp)
        builder.add_dense(rows2, -X, wn)
        builder.add_entries(rows2, bias, 1.0)
        builder.add_entries(rows2, slack, -1.0)

        row_loss = builder.add_rows(1, lower=-INF, upper=self.C * self.init_loss)[0]
        builder.add_entries(row_loss, slack, self.C)

        row_l1 = builder.add_rows(1, lower=-INF, upper=self.l1_w)[0]
        builder.add_entries(row_l1, np.concatenate([wp, wn]), 1.0)

        add_preset_rows(builder, self._active_presets, wp, wn)

        meta = {"wp": wp, "wn": wn}
        return builder.build(), meta

    def _solve_request(self, session, meta):
        k = self.current_feature
        wp = int(meta["wp"][k])
        wn = int(meta["wn"][k])
        var_key = (wp, wn)
        if self._mode == "LB":
            solved, value = self._solve_scalar_lb(session, var_key, wp, wn)
        else:
            solved, value = self._solve_scalar_ub(
                session, var_key, wp, wn, self._sign
            )
        self._set_solved(solved, value)
