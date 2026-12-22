from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .base_cvxproblem import Relevance_CVXProblem


class LUPI_Relevance_CVXProblem(Relevance_CVXProblem):
    def __init__(
        self,
        current_feature: int,
        data: Tuple[np.ndarray, np.ndarray],
        hyperparameters: Dict[str, Any],
        best_model_constraints: Dict[str, float],
        preset_model: Any = None,
        best_model_state: Any = None,
        probeID: int = -1,
    ) -> None:
        super().__init__(
            current_feature,
            data,
            hyperparameters,
            best_model_constraints,
            preset_model,
            best_model_state,
            probeID,
        )

    def preprocessing_data(self, data: Any, best_model_state: Any) -> None:
        lupi_features = best_model_state["lupi_features"]
        X_combined, y = data
        X, X_priv = split_dataset(X_combined, lupi_features)
        self.X_priv: np.ndarray = X_priv
        super().preprocessing_data((X, y), best_model_state)

        assert lupi_features == X_priv.shape[1]
        self.d_priv: int = lupi_features
        # LUPI model, we need to offset the index
        self.lupi_index: int = self.current_feature - self.d
        if self.lupi_index >= 0:
            self.isPriv = True
        else:
            self.isPriv = False

    def init_objective_UB(self, sign: Optional[int] = None, **kwargs: Any) -> None:
        self._mode = "UB"
        effective_sign = sign if sign is not None else kwargs.get("sign")
        self._sign = effective_sign
        self._pos = kwargs.get("pos")
        # We have two models basically with different indexes
        if self.isPriv:
            self._init_objective_UB_LUPI(sign=effective_sign, **kwargs)
        else:
            # We call sibling class of our lupi class, which is the normal problem
            super().init_objective_UB(sign=effective_sign, **kwargs)

    def init_objective_LB(self, **kwargs: Any) -> None:
        self._mode = "LB"
        self._sign = kwargs.get("sign")
        self._pos = kwargs.get("pos")
        # We have two models basically with different indexes
        if self.isPriv:
            self._init_objective_LB_LUPI(**kwargs)
        else:
            # We call sibling class of our lupi class, which is the normal problem
            super().init_objective_LB(**kwargs)

    @abstractmethod
    def _init_objective_LB_LUPI(self, **kwargs: Any) -> None:
        pass

    @abstractmethod
    def _init_objective_UB_LUPI(self, **kwargs: Any) -> None:
        pass


def split_dataset(
    X_combined: np.ndarray, lupi_features: int
) -> Tuple[np.ndarray, np.ndarray]:
    assert X_combined.shape[1] > lupi_features
    X = X_combined[:, :-lupi_features]
    X_priv = X_combined[:, -lupi_features:]
    return X, X_priv


def is_lupi_feature(
    di: int, data: Tuple[np.ndarray, np.ndarray], best_model_state: Dict[str, Any]
) -> bool:
    lupi_features = best_model_state["lupi_features"]
    X_combined, _ = data
    d = X_combined.shape[1] - lupi_features
    lupi_index = di - d
    return lupi_index >= 0
