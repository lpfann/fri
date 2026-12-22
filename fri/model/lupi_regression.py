from itertools import product

import numpy as np
from sklearn.metrics import r2_score
from sklearn.utils import check_X_y

from fri.utils import r2_score_fast

from fri.fastlp import (
    INF,
    LPBuilder,
    add_preset_rows,
    augment_lb_pairs,
    baseline_key,
    solve_cached_model,
    solve_min_t_ge,
)
from fri.model.base_lupi import (
    LUPI_Relevance_CVXProblem,
    split_dataset,
    is_lupi_feature,
)
from fri.model.regression import Regression_Relevance_Bound
from .base_initmodel import LUPI_InitModel
from .base_type import ProblemType


class LUPI_Regression(ProblemType):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lupi_features = None

    @property
    def lupi_features(self):
        return self._lupi_features

    @classmethod
    def parameters(cls):
        return ["C", "epsilon", "scaling_lupi_w", "scaling_lupi_loss"]

    @property
    def get_initmodel_template(cls):
        return LUPI_Regression_SVM

    @property
    def get_cvxproblem_template(cls):
        return LUPI_Regression_Relevance_Bound

    def relax_factors(cls):
        return ["loss_slack", "w_l1_slack"]

    def preprocessing(self, data, lupi_features=None):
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

        return X, y


class LUPI_Regression_SVM(LUPI_InitModel):
    HYPERPARAMETER = ["C", "epsilon", "scaling_lupi_w", "scaling_lupi_loss"]

    def __init__(
        self,
        C=1,
        epsilon=0.1,
        scaling_lupi_w=1,
        scaling_lupi_loss=1,
        lupi_features=None,
    ):
        super().__init__()
        self.epsilon = epsilon
        self.scaling_lupi_loss = scaling_lupi_loss
        self.scaling_lupi_w = scaling_lupi_w
        self.C = C
        self.lupi_features = lupi_features

    def fit(self, X_combined, y, lupi_features=None):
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
            except:
                raise ValueError("No amount of lupi features given.")
        elif self.lupi_features is None:
            self.lupi_features = lupi_features
        X_combined = np.asarray(X_combined, dtype=float)
        X, X_priv = split_dataset(X_combined, self.lupi_features)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        d_priv = int(self.lupi_features)

        # Get parameters from CV model without any feature contstraints
        C = float(self.C)
        epsilon = float(self.epsilon)
        scaling_lupi_w = float(self.scaling_lupi_w)
        scaling_lupi_loss = float(self.scaling_lupi_loss)

        priv_colsum = C * scaling_lupi_loss * X_priv.sum(axis=0)
        priv_l1_cost = 0.25 * scaling_lupi_w

        wp = np.arange(0, d, dtype=np.int64)
        wn = np.arange(d, 2 * d, dtype=np.int64)
        bias = int(2 * d)
        wpp = np.arange(2 * d + 1, 2 * d + 1 + d_priv, dtype=np.int64)
        wpn = np.arange(2 * d + 1 + d_priv, 2 * d + 1 + 2 * d_priv, dtype=np.int64)
        b_priv_pos = int(2 * d + 1 + 2 * d_priv)
        wnp = np.arange(2 * d + 2 + 2 * d_priv, 2 * d + 2 + 3 * d_priv, dtype=np.int64)
        wnn = np.arange(2 * d + 2 + 3 * d_priv, 2 * d + 2 + 4 * d_priv, dtype=np.int64)
        b_priv_neg = int(2 * d + 2 + 4 * d_priv)
        slack = np.arange(
            2 * d + 3 + 4 * d_priv, 2 * d + 3 + 4 * d_priv + n, dtype=np.int64
        )
        ncol = 2 * d + 3 + 4 * d_priv + n

        cost = np.zeros(ncol, dtype=float)
        cost[wp] = 0.5
        cost[wn] = 0.5
        cost[wpp] = priv_colsum + priv_l1_cost
        cost[wpn] = -priv_colsum + priv_l1_cost
        cost[b_priv_pos] = C * scaling_lupi_loss * n
        cost[wnp] = priv_colsum + priv_l1_cost
        cost[wnn] = -priv_colsum + priv_l1_cost
        cost[b_priv_neg] = C * scaling_lupi_loss * n
        cost[slack] = C

        col_lower = np.zeros(ncol, dtype=float)
        col_lower[bias] = -INF
        col_lower[b_priv_pos] = -INF
        col_lower[b_priv_neg] = -INF
        col_upper = np.full(ncol, INF, dtype=float)
        row_lower = np.full(4 * n, -INF, dtype=float)
        row_upper = np.concatenate(
            [
                epsilon - y,
                epsilon + y,
                np.zeros(n, dtype=float),
                np.zeros(n, dtype=float),
            ]
        )

        def build():
            builder = LPBuilder()
            builder.add_vars(d, lb=col_lower[wp], ub=col_upper[wp], cost=cost[wp])
            builder.add_vars(d, lb=col_lower[wn], ub=col_upper[wn], cost=cost[wn])
            builder.add_vars(1, lb=col_lower[bias], ub=col_upper[bias], cost=cost[bias])
            builder.add_vars(
                d_priv, lb=col_lower[wpp], ub=col_upper[wpp], cost=cost[wpp]
            )
            builder.add_vars(
                d_priv, lb=col_lower[wpn], ub=col_upper[wpn], cost=cost[wpn]
            )
            builder.add_vars(
                1,
                lb=col_lower[b_priv_pos],
                ub=col_upper[b_priv_pos],
                cost=cost[b_priv_pos],
            )
            builder.add_vars(
                d_priv, lb=col_lower[wnp], ub=col_upper[wnp], cost=cost[wnp]
            )
            builder.add_vars(
                d_priv, lb=col_lower[wnn], ub=col_upper[wnn], cost=cost[wnn]
            )
            builder.add_vars(
                1,
                lb=col_lower[b_priv_neg],
                ub=col_upper[b_priv_neg],
                cost=cost[b_priv_neg],
            )
            builder.add_vars(
                n, lb=col_lower[slack], ub=col_upper[slack], cost=cost[slack]
            )

            # y - Xw - b <= epsilon + priv_pos + slack
            rows1 = builder.add_rows(n, lower=-INF, upper=row_upper[:n])
            builder.add_dense(rows1, -X, wp)
            builder.add_dense(rows1, X, wn)
            builder.add_entries(rows1, bias, -1.0)
            builder.add_dense(rows1, -X_priv, wpp)
            builder.add_dense(rows1, X_priv, wpn)
            builder.add_entries(rows1, b_priv_pos, -1.0)
            builder.add_entries(rows1, slack, -1.0)

            # Xw + b - y <= epsilon + priv_neg + slack
            rows2 = builder.add_rows(n, lower=-INF, upper=row_upper[n : 2 * n])
            builder.add_dense(rows2, X, wp)
            builder.add_dense(rows2, -X, wn)
            builder.add_entries(rows2, bias, 1.0)
            builder.add_dense(rows2, -X_priv, wnp)
            builder.add_dense(rows2, X_priv, wnn)
            builder.add_entries(rows2, b_priv_neg, -1.0)
            builder.add_entries(rows2, slack, -1.0)

            # priv_function_pos >= 0 / priv_function_neg >= 0
            rows_p = builder.add_rows(n, lower=-INF, upper=row_upper[2 * n : 3 * n])
            builder.add_dense(rows_p, -X_priv, wpp)
            builder.add_dense(rows_p, X_priv, wpn)
            builder.add_entries(rows_p, b_priv_pos, -1.0)

            rows_n = builder.add_rows(n, lower=-INF, upper=row_upper[3 * n :])
            builder.add_dense(rows_n, -X_priv, wnp)
            builder.add_dense(rows_n, X_priv, wnn)
            builder.add_entries(rows_n, b_priv_neg, -1.0)
            return builder.build()

        cache_key = baseline_key("LUPI_Regression_SVM", X, X_priv, y, extra=(d_priv,))
        result = solve_cached_model(
            cache_key, build, cost, col_lower, col_upper, row_lower, row_upper
        )
        if not result.optimal:
            raise ValueError(f"Baseline LUPI regression LP failed: {result.status}")
        x = result.x

        w = x[wp] - x[wn]
        b = float(x[bias])
        w_priv_pos = x[wpp] - x[wpn]
        w_priv_neg = x[wnp] - x[wnn]
        b_priv_pos_val = float(x[b_priv_pos])
        b_priv_neg_val = float(x[b_priv_neg])
        slack_val = x[slack]

        priv_function_pos = X_priv @ w_priv_pos + b_priv_pos_val
        priv_function_neg = X_priv @ w_priv_neg + b_priv_neg_val

        self.model_state = {
            "signs_pos": priv_function_pos > 0,
            "signs_neg": priv_function_neg > 0,
            "w": w,
            "w_priv_pos": w_priv_pos,
            "w_priv_neg": w_priv_neg,
            "b": b,
            "b_priv_pos": b_priv_pos_val,
            "b_priv_neg": b_priv_neg_val,
            "lupi_features": lupi_features,
        }
        w_l1 = float(np.linalg.norm(w, ord=1))
        w_priv_pos_l1 = float(np.linalg.norm(w_priv_pos, ord=1))
        w_priv_neg_l1 = float(np.linalg.norm(w_priv_neg, ord=1))
        w_priv_l1 = w_priv_pos_l1 + w_priv_neg_l1
        priv_loss = float(np.sum(priv_function_pos) + np.sum(priv_function_neg))
        loss = float(scaling_lupi_loss * priv_loss + np.sum(slack_val))
        self.constraints = {
            "priv_loss": priv_loss,
            "scaling_lupi_loss": scaling_lupi_loss,
            "loss": loss,
            "w_l1": w_l1,
            "w_priv_l1": w_priv_l1,
            "w_priv_pos_l1": w_priv_pos_l1,
            "w_priv_neg_l1": w_priv_neg_l1,
        }
        return self

    @property
    def SOLVER_PARAMS(cls):
        return {"solver": "ECOS", "verbose": False}

    def predict(self, X):
        """
        Method to predict points using svm classification rule.
        We use both normal and priv. features.
        This function is mainly used for CV purposes to find the best parameters according to score.

        Parameters
        ----------
        X : numpy.ndarray
        """
        X, X_priv = split_dataset(X, self.lupi_features)
        w = self.model_state["w"]
        b = self.model_state["b"]

        y = np.dot(X, w) + b

        return y

    def score(self, X, y, **kwargs):
        prediction = self.predict(X)

        score = r2_score_fast(y, prediction)
        return score


class LUPI_Regression_Relevance_Bound(
    LUPI_Relevance_CVXProblem, Regression_Relevance_Bound
):
    @classmethod
    def generate_upper_bound_problem(
        cls,
        best_hyperparameters,
        init_constraints,
        best_model_state,
        data,
        di,
        preset_model,
        probeID=-1,
    ):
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
            for sign, pos in product([1, -1], [True, False]):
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

    def _init_objective_LB_LUPI(self, **kwargs):
        pass

    def _init_objective_UB_LUPI(self, pos=None, sign=None, **kwargs):
        pass

    def _init_constraints(self, parameters, init_model_constraints):
        self.l1_w = float(init_model_constraints["w_l1"])
        self.l1_priv_w_pos = float(init_model_constraints["w_priv_pos_l1"])
        self.l1_priv_w_neg = float(init_model_constraints["w_priv_neg_l1"])
        self.init_loss = float(init_model_constraints["loss"])
        self.epsilon = float(parameters["epsilon"])
        self.scaling_lupi_loss = float(init_model_constraints["scaling_lupi_loss"])

    def _build_base_lp(self):
        n, d, d_priv = self.n, self.d, self.d_priv
        X = self.X.astype(float)
        X_priv = self.X_priv.astype(float)
        y = self.y.astype(float)

        builder = LPBuilder()
        wp = builder.add_vars(d, lb=0.0, ub=INF)
        wn = builder.add_vars(d, lb=0.0, ub=INF)
        bias = builder.add_vars(1, lb=-INF, ub=INF)[0]
        wpp = builder.add_vars(d_priv, lb=0.0, ub=INF)
        wpn = builder.add_vars(d_priv, lb=0.0, ub=INF)
        b_priv_pos = builder.add_vars(1, lb=-INF, ub=INF)[0]
        wnp = builder.add_vars(d_priv, lb=0.0, ub=INF)
        wnn = builder.add_vars(d_priv, lb=0.0, ub=INF)
        b_priv_neg = builder.add_vars(1, lb=-INF, ub=INF)[0]
        slack = builder.add_vars(n, lb=0.0, ub=INF)

        # y - Xw - b <= epsilon + priv_pos + slack
        rows1 = builder.add_rows(n, lower=-INF, upper=self.epsilon - y)
        builder.add_dense(rows1, -X, wp)
        builder.add_dense(rows1, X, wn)
        builder.add_entries(rows1, bias, -1.0)
        builder.add_dense(rows1, -X_priv, wpp)
        builder.add_dense(rows1, X_priv, wpn)
        builder.add_entries(rows1, b_priv_pos, -1.0)
        builder.add_entries(rows1, slack, -1.0)

        # Xw + b - y <= epsilon + priv_neg + slack
        rows2 = builder.add_rows(n, lower=-INF, upper=self.epsilon + y)
        builder.add_dense(rows2, X, wp)
        builder.add_dense(rows2, -X, wn)
        builder.add_entries(rows2, bias, 1.0)
        builder.add_dense(rows2, -X_priv, wnp)
        builder.add_dense(rows2, X_priv, wnn)
        builder.add_entries(rows2, b_priv_neg, -1.0)
        builder.add_entries(rows2, slack, -1.0)

        rows_p = builder.add_rows(n, lower=-INF, upper=0.0)
        builder.add_dense(rows_p, -X_priv, wpp)
        builder.add_dense(rows_p, X_priv, wpn)
        builder.add_entries(rows_p, b_priv_pos, -1.0)

        rows_n = builder.add_rows(n, lower=-INF, upper=0.0)
        builder.add_dense(rows_n, -X_priv, wnp)
        builder.add_dense(rows_n, X_priv, wnn)
        builder.add_entries(rows_n, b_priv_neg, -1.0)

        # loss = sum(priv_pos + priv_neg + slack) <= init_loss
        row_loss = builder.add_rows(1, lower=-INF, upper=self.init_loss)[0]
        colsum = X_priv.sum(axis=0)
        builder.add_entries(row_loss, wpp, colsum)
        builder.add_entries(row_loss, wpn, -colsum)
        builder.add_entries(row_loss, b_priv_pos, float(n))
        builder.add_entries(row_loss, wnp, colsum)
        builder.add_entries(row_loss, wnn, -colsum)
        builder.add_entries(row_loss, b_priv_neg, float(n))
        builder.add_entries(row_loss, slack, 1.0)

        # ||w||_1 + ||w_priv_pos||_1 + ||w_priv_neg||_1 <= l1_w
        row_l1 = builder.add_rows(1, lower=-INF, upper=self.l1_w)[0]
        builder.add_entries(row_l1, np.concatenate([wp, wn, wpp, wpn, wnp, wnn]), 1.0)

        add_preset_rows(builder, self._active_presets, wp, wn)

        meta = {
            "wp": wp,
            "wn": wn,
            "wpp": wpp,
            "wpn": wpn,
            "wnp": wnp,
            "wnn": wnn,
        }
        lp_model, meta = augment_lb_pairs(builder.build(), meta, zip(wp, wn))
        return lp_model, meta

    def _solve_request(self, session, meta):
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
        p_pos = int(meta["wpp"][k])
        p_neg = int(meta["wpn"][k])
        n_pos = int(meta["wnp"][k])
        n_neg = int(meta["wnn"][k])

        if self._mode == "LB":
            cache_key = ("joint_lb_lupireg", k)
            if cache_key in session.cache:
                solved, value = session.cache[cache_key]
            else:
                expressions = [
                    [(p_pos, 1.0), (p_neg, -1.0)],
                    [(p_pos, -1.0), (p_neg, 1.0)],
                    [(n_pos, 1.0), (n_neg, -1.0)],
                    [(n_pos, -1.0), (n_neg, 1.0)],
                ]
                solved, value = solve_min_t_ge(session.model, expressions)
                session.store_cached(cache_key, (solved, value))
            self._set_solved(solved, value)
            return

        if self._pos:
            pos_col, neg_col = p_pos, p_neg
        else:
            pos_col, neg_col = n_pos, n_neg
        var_key = (pos_col, neg_col)
        solved, value = self._solve_scalar_ub(
            session, var_key, pos_col, neg_col, self._sign
        )
        self._set_solved(solved, value)
