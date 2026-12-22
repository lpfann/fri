import numpy as np
from sklearn import preprocessing
from sklearn.metrics import fbeta_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_X_y
from sklearn.utils.multiclass import unique_labels

from fri.fastlp import INF, LPBuilder, add_preset_rows, solve_model
from .base_initmodel import InitModel
from .base_lupi import LUPI_Relevance_CVXProblem, split_dataset
from .base_type import ProblemType
from .classification import Classification_Relevance_Bound


class LUPI_Classification(ProblemType):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lupi_features = None

    @property
    def lupi_features(self):
        return self._lupi_features

    @classmethod
    def parameters(cls):
        return ["C", "scaling_lupi_w", "scaling_lupi_loss"]

    @property
    def get_initmodel_template(cls):
        return LUPI_Classification_SVM

    @property
    def get_cvxproblem_template(cls):
        return LUPI_Classification_Relevance_Bound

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

        # Store the classes seen during fit
        classes_ = unique_labels(y)

        if len(classes_) > 2:
            raise ValueError("Only binary class data supported")

        # Negative class is set to -1 for decision surface
        y = preprocessing.LabelEncoder().fit_transform(y)
        y[y == 0] = -1

        return X, y


class LUPI_Classification_SVM(InitModel):
    HYPERPARAMETER = ["C", "scaling_lupi_w", "scaling_lupi_loss"]

    def __init__(self, C=1, scaling_lupi_w=1, scaling_lupi_loss=1, lupi_features=None):
        super().__init__()
        self.lupi_features = lupi_features
        self.scaling_lupi_loss = scaling_lupi_loss
        self.scaling_lupi_w = scaling_lupi_w
        self.C = C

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
        (n, d) = X.shape
        d_priv = int(self.lupi_features)

        # Get parameters from CV model without any feature contstraints
        C = float(self.get_params()["C"])
        scaling_lupi_w = float(self.get_params()["scaling_lupi_w"])
        scaling_lupi_loss = float(self.get_params()["scaling_lupi_loss"])

        priv_colsum = C * scaling_lupi_loss * X_priv.sum(axis=0)
        builder = LPBuilder()
        wp = builder.add_vars(d, lb=0.0, ub=INF, cost=0.5)
        wn = builder.add_vars(d, lb=0.0, ub=INF, cost=0.5)
        wpp = builder.add_vars(
            d_priv, lb=0.0, ub=INF, cost=priv_colsum + 0.5 * scaling_lupi_w
        )
        wpn = builder.add_vars(
            d_priv, lb=0.0, ub=INF, cost=-priv_colsum + 0.5 * scaling_lupi_w
        )
        bias = builder.add_vars(1, lb=-INF, ub=INF)[0]
        b_priv = builder.add_vars(
            1, lb=-INF, ub=INF, cost=C * scaling_lupi_loss * n
        )[0]
        slack = builder.add_vars(n, lb=0.0, ub=INF, cost=C)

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

        result = solve_model(builder.build())
        if not result.optimal:
            raise ValueError(f"Baseline LUPI classification LP failed: {result.status}")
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
        loss = float(
            scaling_lupi_loss * np.sum(priv_function) + np.sum(slack_val)
        )
        w_l1 = float(np.linalg.norm(w, ord=1))
        w_priv_l1 = float(np.linalg.norm(w_priv, ord=1))
        self.constraints = {"loss": loss, "w_l1": w_l1, "w_priv_l1": w_priv_l1}
        return self

    def predict(self, X):
        X, X_priv = split_dataset(X, self.lupi_features)
        w = self.model_state["w"]
        b = self.model_state["b"]

        # Simple hyperplane classification rule
        f = np.dot(X, w) + b
        y = f >= 0
        y = y.astype(int)

        # Format binary as signed unit vector
        y[y == 0] = -1

        return y

    def score(self, X, y, **kwargs):
        prediction = self.predict(X)

        # Negative class is set to -1 for decision surface
        y = LabelEncoder().fit_transform(y)
        y[y == 0] = -1

        # Using weighted f1 score to have a stable score for imbalanced datasets
        score = fbeta_score(y, prediction, beta=1, average="weighted")
        if "verbose" in kwargs:
            return classification_report(y, prediction)
        return score


class LUPI_Classification_Relevance_Bound(
    LUPI_Relevance_CVXProblem, Classification_Relevance_Bound
):
    def _init_objective_UB_LUPI(self, sign=None, **kwargs):
        pass

    def _init_objective_LB_LUPI(self, **kwargs):
        pass

    def _init_constraints(self, parameters, init_model_constraints):
        self.l1_w = float(init_model_constraints["w_l1"])
        self.l1_priv_w = float(init_model_constraints["w_priv_l1"])
        self.init_loss = float(init_model_constraints["loss"])

    def _build_base_lp(self):
        n, d, d_priv = self.n, self.d, self.d_priv
        X = self.X.astype(float)
        X_priv = self.X_priv.astype(float)
        y = self.y.astype(float)

        builder = LPBuilder()
        wp = builder.add_vars(d, lb=0.0, ub=INF)
        wn = builder.add_vars(d, lb=0.0, ub=INF)
        wpp = builder.add_vars(d_priv, lb=0.0, ub=INF)
        wpn = builder.add_vars(d_priv, lb=0.0, ub=INF)
        bias = builder.add_vars(1, lb=-INF, ub=INF)[0]
        b_priv = builder.add_vars(1, lb=-INF, ub=INF)[0]
        slack = builder.add_vars(n, lb=0.0, ub=INF)

        yX = X * y[:, None]
        yXp = X_priv * y[:, None]

        # y (Xw + b) >= 1 - y (X_priv w_priv + b_priv) - slack
        rows = builder.add_rows(n, lower=-INF, upper=-1.0)
        builder.add_dense(rows, -yX, wp)
        builder.add_dense(rows, yX, wn)
        builder.add_dense(rows, -yXp, wpp)
        builder.add_dense(rows, yXp, wpn)
        builder.add_entries(rows, bias, -y)
        builder.add_entries(rows, b_priv, -y)
        builder.add_entries(rows, slack, -1.0)

        # priv_function >= 0
        rows_priv = builder.add_rows(n, lower=-INF, upper=0.0)
        builder.add_dense(rows_priv, -X_priv, wpp)
        builder.add_dense(rows_priv, X_priv, wpn)
        builder.add_entries(rows_priv, b_priv, -1.0)

        # sum(priv_function) + sum(slack) <= init_loss
        row_loss = builder.add_rows(1, lower=-INF, upper=self.init_loss)[0]
        colsum = X_priv.sum(axis=0)
        builder.add_entries(row_loss, wpp, colsum)
        builder.add_entries(row_loss, wpn, -colsum)
        builder.add_entries(row_loss, b_priv, float(n))
        builder.add_entries(row_loss, slack, 1.0)

        # ||w||_1 + ||w_priv||_1 <= l1_w + l1_priv_w
        row_l1 = builder.add_rows(
            1, lower=-INF, upper=self.l1_w + self.l1_priv_w
        )[0]
        builder.add_entries(row_l1, np.concatenate([wp, wn, wpp, wpn]), 1.0)

        add_preset_rows(builder, self._active_presets, wp, wn)

        meta = {"wp": wp, "wn": wn, "wpp": wpp, "wpn": wpn}
        return builder.build(), meta

    def _solve_request(self, session, meta):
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


