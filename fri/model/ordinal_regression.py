import numpy as np
from scipy import sparse
from sklearn.metrics import make_scorer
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


class OrdinalRegression(ProblemType):
    """
    Ordinal regression problem type for FRI.
    """

    @classmethod
    def parameters(cls):
        """
        Get parameters for ordinal regression.
        """
        return ["C"]

    @property
    def get_initmodel_template(cls):
        """
        Get initial model template.
        """
        return OrdinalRegression_SVM

    @property
    def get_cvxproblem_template(cls):
        """
        Get CVX problem template.
        """
        return OrdinalRegression_Relevance_Bound

    def relax_factors(cls):
        """
        Get relaxation factors.
        """
        return ["loss_slack", "w_l1_slack"]

    def preprocessing(self, data, **kwargs):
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

    HYPERPARAMETER = ["C"]

    def __init__(self, C=1):
        """
        Initialize ordinal regression SVM.
        """
        super().__init__()
        self.C = C

    def fit(self, X, y, **kwargs):
        """
        Fit the ordinal regression model via its LP dual.
        """
        (n, d) = X.shape
        C = float(self.get_params()["C"])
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

        # Rows 0..d-1:     X^T(alpha - beta) <= 1
        # Rows d..2d-1:    -X^T(alpha - beta) <= 1
        # Rows 2d..:       stationarity for b_s boundaries = 0
        zero_gamma = sparse.csr_matrix((d, ng))
        top = sparse.hstack(
            [
                sparse.csr_matrix(X[a_samples].T),
                sparse.csr_matrix(-X[b_samples].T),
                zero_gamma,
            ],
            format="csr",
        )

        eq_rows = []
        eq_cols = []
        eq_vals = []
        # alpha_i: -1 in boundary row bin_i
        if na:
            eq_rows.append(bin_idx[a_samples])
            eq_cols.append(np.arange(na))
            eq_vals.append(-np.ones(na))
        # beta_i: +1 in boundary row bin_i - 1
        if nb:
            eq_rows.append(bin_idx[b_samples] - 1)
            eq_cols.append(na + np.arange(nb))
            eq_vals.append(np.ones(nb))
        # gamma_j: +1 in row j, -1 in row j+1 (for j in 0..ng-1)
        if ng:
            j = np.arange(ng)
            eq_rows.append(j)
            eq_cols.append(na + nb + j)
            eq_vals.append(np.ones(ng))
            eq_rows.append(j + 1)
            eq_cols.append(na + nb + j)
            eq_vals.append(-np.ones(ng))
        if eq_vals:
            eq_matrix = sparse.coo_matrix(
                (
                    np.concatenate(eq_vals).astype(float),
                    (np.concatenate(eq_rows), np.concatenate(eq_cols)),
                ),
                shape=(n_bins - 1, ncol),
            ).tocsr()
        else:
            eq_matrix = sparse.csr_matrix((n_bins - 1, ncol))
        a_matrix = sparse.vstack([top, -top, eq_matrix], format="csc")

        cost = np.concatenate([-np.ones(na + nb), np.zeros(ng)])
        col_lower = np.zeros(ncol, dtype=float)
        col_upper = np.concatenate(
            [np.full(na + nb, C, dtype=float), np.full(ng, INF, dtype=float)]
        )
        row_lower = np.concatenate(
            [np.full(2 * d, -INF, dtype=float), np.zeros(n_bins - 1)]
        )
        row_upper = np.concatenate(
            [np.ones(2 * d, dtype=float), np.zeros(n_bins - 1)]
        )
        model = LPModel(
            ncol,
            2 * d + (n_bins - 1),
            cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            a_matrix,
        )
        result = solve_model(model)
        if not result.optimal:
            raise ValueError(f"Baseline ordinal LP failed: {result.status}")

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

    def predict(self, X):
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

    def score(self, X, y, error_type="mmae", return_error=False, **kwargs):
        """
        Compute ordinal regression score.
        """

        X, y = check_X_y(X, y)

        prediction = self.predict(X)
        score = ordinal_scores(y, prediction, error_type, return_error=return_error)

        return score

    def make_scorer(self):
        """
        Make scorer for ordinal regression.
        """
        # Use multiple scores for ordinal regression
        mze = make_scorer(ordinal_scores, error_type="mze")
        mae = make_scorer(ordinal_scores, error_type="mae")
        mmae = make_scorer(ordinal_scores, error_type="mmae")
        scorer = {"mze": mze, "mae": mae, "mmae": mmae}
        return scorer, "mmae"


def ordinal_scores(y, prediction, error_type, return_error=False):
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

    def mze(prediction, y):
        """
        Mean zero error.
        """
        return np.sum(prediction != y)

    def mae(prediction, y):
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
        sum = 0
        for i in range(n_bins):
            samples = y == i
            n_samples = np.sum(samples)
            if n_samples > 0:
                bin_error = mae(prediction[samples], y[samples]) / n_samples
                sum += bin_error

        error = sum / n_bins
        score = (max_dist - error) / max_dist
    else:
        raise ValueError("error_type {} not available!'".format(error_type))

    if return_error:
        return error
    else:
        return score


class OrdinalRegression_Relevance_Bound(Relevance_CVXProblem):
    """
    Ordinal regression relevance bound problem.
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
        self.l1_w = float(init_model_constraints["w_l1"])
        self.init_loss = float(init_model_constraints["loss"])
        self.C = float(parameters["C"])
        self.n_bins = len(np.unique(self.y))

    def _lp_extra_key(self):
        return (self.n_bins,)

    def _build_base_lp(self):
        n, d = self.n, self.d
        X = self.X.astype(float)
        y = self.y
        X = np.asarray(X, dtype=float)
        n_bins = self.n_bins
        n_boundaries = n_bins - 1

        builder = LPBuilder()
        wp = builder.add_vars(d, lb=0.0, ub=INF)
        wn = builder.add_vars(d, lb=0.0, ub=INF)
        b_s = builder.add_vars(n_boundaries, lb=-INF, ub=INF)
        slack_left = builder.add_vars(n, lb=0.0, ub=INF)
        slack_right = builder.add_vars(n, lb=0.0, ub=INF)

        for i in range(n_bins - 1):
            indices = np.where(y == i)[0]
            if indices.size == 0:
                continue
            rows = builder.add_rows(indices.size, lower=-INF, upper=-1.0)
            builder.add_dense(rows, X[indices], wp)
            builder.add_dense(rows, -X[indices], wn)
            builder.add_entries(rows, slack_left[indices], -1.0)
            builder.add_entries(rows, b_s[i], -1.0)

        for i in range(1, n_bins):
            indices = np.where(y == i)[0]
            if indices.size == 0:
                continue
            rows = builder.add_rows(indices.size, lower=-INF, upper=-1.0)
            builder.add_dense(rows, -X[indices], wp)
            builder.add_dense(rows, X[indices], wn)
            builder.add_entries(rows, slack_right[indices], -1.0)
            builder.add_entries(rows, b_s[i - 1], 1.0)

        for i in range(n_bins - 2):
            row = builder.add_rows(1, lower=-INF, upper=0.0)[0]
            builder.add_entries(row, b_s[i], 1.0)
            builder.add_entries(row, b_s[i + 1], -1.0)

        row_loss = builder.add_rows(1, lower=-INF, upper=self.C * self.init_loss)[0]
        builder.add_entries(
            row_loss, np.concatenate([slack_left, slack_right]), self.C
        )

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
