import numpy as np
from scipy import sparse
from sklearn import preprocessing
from sklearn.metrics import fbeta_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_X_y
from sklearn.utils.multiclass import unique_labels

from fri.fastlp import (
    INF,
    LPBuilder,
    LPModel,
    add_preset_rows,
    solve_model,
)
from fri.model.base_cvxproblem import Relevance_CVXProblem
from fri.model.base_initmodel import InitModel
from .base_type import ProblemType


class Classification(ProblemType):
    """
    Classification problem type for FRI.
    """

    @classmethod
    def parameters(cls):
        """
        Get parameters for classification.
        """
        return ["C"]

    @property
    def get_initmodel_template(cls):
        """
        Get initial model template.
        """
        return Classification_SVM

    @property
    def get_cvxproblem_template(cls):
        """
        Get CVX problem template.
        """
        return Classification_Relevance_Bound

    def relax_factors(cls):
        """
        Get relaxation factors.
        """
        return ["loss_slack", "w_l1_slack"]

    def preprocessing(self, data, **kwargs):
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

    def __init__(self, C=1):
        """
        Initialize SVM classifier.
        """
        super().__init__()
        self.C = C

    def fit(self, X, y, **kwargs):
        """
        Fit the SVM model via the (much smaller) LP dual.

        Primal: min ||w||_1 + C sum(slack) s.t. y_i (x_i w + b) + slack_i >= 1
        Dual:   max sum(alpha) s.t. |X^T(alpha*y)|_inf <= 1,
                sum(alpha*y) = 0, 0 <= alpha <= C
        """
        (n, d) = X.shape
        C = self.get_params()["C"]
        y = np.asarray(y, dtype=float)

        yX = X * y[:, None]
        top = sparse.csr_matrix(yX.T)
        a_matrix = sparse.vstack(
            [top, -top, sparse.csr_matrix(y[None, :])], format="csc"
        )

        cost = -np.ones(n, dtype=float)
        col_lower = np.zeros(n, dtype=float)
        col_upper = np.full(n, float(C), dtype=float)
        row_lower = np.concatenate(
            [np.full(2 * d, -INF, dtype=float), [0.0]]
        )
        row_upper = np.concatenate([np.ones(2 * d, dtype=float), [0.0]])
        model = LPModel(
            n, 2 * d + 1, cost, col_lower, col_upper, row_lower, row_upper, a_matrix
        )
        result = solve_model(model)
        if not result.optimal:
            raise ValueError(f"Baseline classification LP failed: {result.status}")

        rd = result.row_dual
        w = rd[d : 2 * d] - rd[:d]
        b = -rd[2 * d]

        slack = np.maximum(0.0, 1.0 - y * (X @ w + b))
        self.model_state = {"w": w, "b": float(b), "slack": slack}

        loss = float(np.sum(slack))
        w_l1 = float(np.linalg.norm(w, ord=1))
        self.constraints = {"loss": loss, "w_l1": w_l1}
        return self

    def predict(self, X):
        """
        Predict class labels.
        """
        w = self.model_state["w"]
        b = self.model_state["b"]
        y = np.dot(X, w) + b >= 0
        y = y.astype(int)
        y[y == 0] = -1
        return y

    def score(self, X, y, **kwargs):
        """
        Compute classification score.
        """
        prediction = self.predict(X)

        # Negative class is set to -1 for decision surface
        y = LabelEncoder().fit_transform(y)
        y[y == 0] = -1

        # Using weighted f1 score to have a stable score for imbalanced datasets
        score = fbeta_score(y, prediction, beta=1, average="weighted")
        if "verbose" in kwargs:
            return classification_report(y, prediction)
        return score


class Classification_Relevance_Bound(Relevance_CVXProblem):
    """
    Classification relevance bound problem.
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

    def _build_base_lp(self):
        n, d = self.n, self.d
        X = self.X
        y = self.y.astype(float)

        builder = LPBuilder()
        wp = builder.add_vars(d, lb=0.0, ub=INF)
        wn = builder.add_vars(d, lb=0.0, ub=INF)
        bias = builder.add_vars(1, lb=-INF, ub=INF)[0]
        slack = builder.add_vars(n, lb=0.0, ub=INF)

        # y_i (X_i (wp - wn) + b) + slack_i >= 1
        rows = builder.add_rows(n, lower=-INF, upper=-1.0)
        yX = X * y[:, None]
        builder.add_dense(rows, -yX, wp)
        builder.add_dense(rows, yX, wn)
        builder.add_entries(rows, bias, -y)
        builder.add_entries(rows, slack, -1.0)

        # C * loss <= C * init_loss
        row_loss = builder.add_rows(1, lower=-INF, upper=self.C * self.init_loss)[0]
        builder.add_entries(row_loss, slack, self.C)

        # ||w||_1 <= l1_w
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
