from abc import ABC, abstractmethod

import numpy as np

from fri.fastlp import get_relevance_session


class _ObjectiveProxy:
    """Minimal stand-in for the old cvxpy objective object (``.value``)."""

    def __init__(self, value=None):
        self.value = value


class Relevance_CVXProblem(ABC):
    def __repr__(self) -> str:
        if self.isLowerBound:
            lower = "Lower"
        else:
            lower = "Upper"
        name = f"{lower}_{self.current_feature}_{self.__class__.__name__}"
        state = ""
        for s in self.init_hyperparameters.items():
            state += f"{s[0]}:{s[1]}, "
        for s in self.init_model_constraints.items():
            state += f"{s[0]}:{s[1]}, "
        state = "(" + state[:-2] + ")"
        if self.isProbe:
            prefix = f"Probe_{self.probeID}"
        else:
            prefix = ""
        return prefix + name + state

    def __init__(
        self,
        current_feature: int,
        data: tuple,
        hyperparameters,
        best_model_constraints,
        preset_model=None,
        best_model_state=None,
        probeID=-1,
        **kwargs,
    ) -> None:
        self._probeID = probeID
        self._feature_relevance = None
        self.isLowerBound = None
        self._is_solved = False
        self._solved_relevance = None
        self._solver_status = "not_solved"
        self._objective = _ObjectiveProxy(None)
        self._mode = None
        self._sign = None
        self._pos = None

        # General data
        self.current_feature = current_feature
        self.preset_model = preset_model
        self.best_model_state = best_model_state
        # Keep the original data array object alive for weakref cache keys.
        self._data_root = data[0]
        self._raw_data = data

        self.preprocessing_data(data, best_model_state)

        # Initialize model specific constraint parameters
        self._constraints = []
        self.w = None
        self._active_presets = ()
        self._init_constraints(hyperparameters, best_model_constraints)

        if self.preset_model is not None:
            self._add_preset_constraints(self.preset_model, best_model_constraints)

        self.init_hyperparameters = hyperparameters
        self.init_model_constraints = best_model_constraints

    def preprocessing_data(self, data, best_model_state):
        X, y = data
        self.n = X.shape[0]
        self.d = X.shape[1]
        self.X = X
        self.y = np.array(y)

    @property
    def constraints(self):
        return self._constraints

    def add_constraint(self, new):
        self._constraints.append(new)

    @property
    def objective(self):
        return self._objective

    @property
    def solved_relevance(self):
        if self.is_solved:
            return self._solved_relevance
        else:
            raise Exception("Problem not solved. No feature relevance computed.")

    @property
    def probeID(self):
        return self._probeID

    @property
    def isProbe(self):
        return self.probeID >= 0

    @abstractmethod
    def _init_constraints(self, parameters, init_model_constraints):
        pass

    @abstractmethod
    def init_objective_UB(self, **kwargs):
        pass

    @abstractmethod
    def init_objective_LB(self, **kwargs):
        pass

    @abstractmethod
    def _build_base_lp(self):
        """Return ``(LPModel, meta)`` for this problem's data/constraints."""
        pass

    @abstractmethod
    def _solve_request(self, session, meta):
        """Solve this object's bound request using shared session/meta."""
        pass

    @property
    def cvx_problem(self):
        # Kept for backwards compatibility; no cvxpy problem exists anymore.
        return None

    @property
    def is_solved(self):
        return self._is_solved

    @property
    def accepted_status(self):
        return ["optimal", "optimal_inaccurate"]

    def _set_solved(self, solved, value=None):
        self._is_solved = bool(solved)
        if solved:
            self._solver_status = "optimal"
            self._solved_relevance = float(value)
            self._objective.value = self._solved_relevance
        else:
            self._solver_status = "infeasible"
            self._solved_relevance = None
            self._objective.value = None

    @staticmethod
    def _hashable_value(value):
        if isinstance(value, np.ndarray):
            return tuple(float(v) for v in value.ravel())
        if isinstance(value, (np.floating, float)):
            return float(value)
        if isinstance(value, (np.integer, int)):
            return int(value)
        if isinstance(value, (list, tuple)):
            return tuple(Relevance_CVXProblem._hashable_value(v) for v in value)
        try:
            hash(value)
            return value
        except TypeError:
            return repr(value)

    def _lp_keys(self):
        hyper = tuple(
            sorted(
                (str(k), self._hashable_value(v))
                for k, v in self.init_hyperparameters.items()
            )
        )
        constraints = tuple(
            sorted(
                (str(k), self._hashable_value(v))
                for k, v in self.init_model_constraints.items()
            )
        )
        presets = tuple(
            (int(f), float(lo), float(hi))
            for f, lo, hi in self._active_presets
        )
        extra = self._lp_extra_key()
        y_hash = hash(self.y.tobytes())
        root = self._data_root
        data_identity = (
            id(root),
            tuple(getattr(root, "shape", ())),
            tuple(getattr(root, "strides", ())),
            str(getattr(root, "dtype", "")),
        )
        structural_key = (
            self.__class__.__module__,
            self.__class__.__name__,
            self.n,
            self.d,
            getattr(self, "d_priv", None),
            extra,
            hyper,
            constraints,
            presets,
            y_hash,
        )
        session_key = (structural_key, data_identity, y_hash)
        return session_key, structural_key

    def _lp_extra_key(self):
        return ()

    def solve(self):
        session_key, structural_key = self._lp_keys()
        session = get_relevance_session(
            session_key,
            structural_key,
            self._build_base_lp,
            self._data_root,
        )
        self._solve_request(session, session.meta)
        return self

    def _retrieve_result(self):
        return self.current_feature, self._solved_relevance

    @property
    def solver_kwargs(self):
        return {}

    def _add_preset_constraints(self, preset_model: dict, best_model_constraints):
        active = []
        for feature, current_preset in preset_model.items():
            # Skip current feature
            if feature == self.current_feature:
                continue

            arr = np.asarray(current_preset, dtype=float).ravel()
            # Skip unset values
            if np.all(np.isnan(arr)):
                continue

            preset_low = float(arr[0])
            preset_high = float(arr[1]) if arr.size > 1 else preset_low

            # a weight bigger than the optimal model L1 makes no sense
            assert abs(preset_low) <= best_model_constraints["w_l1"]
            assert abs(preset_high) <= best_model_constraints["w_l1"]

            # We add a pair of constraints depending on sign of known coefficient
            if preset_low >= 0:
                lower, upper = preset_low, preset_high
            else:
                lower, upper = preset_high, preset_low
            active.append((int(feature), lower, upper))
        self._active_presets = tuple(sorted(active))

    # ------------------------------------------------------------------
    # Shared scalar bound helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _scalar_max(session, var_key, pos_col, neg_col, sign):
        """Return (optimal, max(sign * (pos_col - neg_col)))."""
        cache_key = ("scalar_max", var_key, int(sign))
        terms = [(int(pos_col), float(sign)), (int(neg_col), -float(sign))]
        return session.max_linear(cache_key, terms)

    @classmethod
    def _solve_scalar_lb(cls, session, var_key, pos_col, neg_col):
        ok_plus, max_v = cls._scalar_max(session, var_key, pos_col, neg_col, 1)
        if not ok_plus:
            return False, None
        ok_minus, max_neg_v = cls._scalar_max(session, var_key, pos_col, neg_col, -1)
        if not ok_minus:
            return False, None
        # max_v = max(v), max_neg_v = max(-v) = -min(v)
        # min |v| = max(0, min(v), -max(v))
        value = max(0.0, -max_neg_v, -max_v)
        return True, value

    @classmethod
    def _solve_scalar_ub(cls, session, var_key, pos_col, neg_col, sign):
        if sign is None:
            sign = 1
        ok, max_val = cls._scalar_max(session, var_key, pos_col, neg_col, sign)
        if not ok:
            return False, None
        # The old formulation had t >= 0 and t <= sign * v.  It is feasible
        # only when the maximum of sign * v is non-negative.
        if max_val < -1e-9:
            return False, None
        return True, max(0.0, max_val)

    @classmethod
    def generate_lower_bound_problem(
        cls,
        best_hyperparameters,
        init_constraints,
        best_model_state,
        data,
        di,
        preset_model,
        probeID=-1,
    ):
        problem = cls(
            di,
            data,
            best_hyperparameters,
            init_constraints,
            preset_model=preset_model,
            best_model_state=best_model_state,
            probeID=probeID,
        )
        problem.init_objective_LB()
        problem.isLowerBound = True
        yield problem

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
        for sign in [-1, 1]:
            problem = cls(
                di,
                data,
                best_hyperparameters,
                init_constraints,
                preset_model=preset_model,
                best_model_state=best_model_state,
                probeID=probeID,
            )
            problem.init_objective_UB(sign=sign)
            problem.isLowerBound = False
            yield problem

    @classmethod
    def aggregate_min_candidates(cls, min_problems_candidates):
        vals = [candidate.solved_relevance for candidate in min_problems_candidates]
        min_value = min(vals)
        return min_value

    @classmethod
    def aggregate_max_candidates(cls, max_problems_candidates):
        vals = [candidate.solved_relevance for candidate in max_problems_candidates]
        max_value = max(vals)
        return max_value
