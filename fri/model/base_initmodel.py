"""
Base class for our initial baseline models which are used in Gridsearch.
They store the constant parameters needed in the model
    and the dynamic instance attributes when fitted.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, Tuple

import numpy as np
from sklearn.base import BaseEstimator


class InitModel(ABC, BaseEstimator):
    HYPERPARAMETER: ClassVar[Any] = {}
    SOLVER_PARAMS: ClassVar[Any] = {"solver": "ECOS"}

    def __init__(self, **parameters: Any) -> None:
        self.model_state: Dict[str, Any] = {}
        self.constraints: Dict[str, float] = {}

    @abstractmethod
    def fit(self, X: Any, y: Any, /, **kwargs: Any) -> InitModel:
        pass

    @abstractmethod
    def predict(self, X: Any) -> np.ndarray:
        pass

    @abstractmethod
    def score(self, X: Any, y: Any, **kwargs: Any) -> Any:
        pass

    def make_scorer(self) -> Tuple[Any, Any]:
        return None, None

    @property
    def L1_factor(self) -> float:
        try:
            return self.constraints["w_l1"]
        except KeyError:
            raise NotImplementedError(
                "Baseline model does not provide (L1) normalization constant. Expected l1 norm of model weights (e.g. w)."
            ) from None


class LUPI_InitModel(InitModel):
    @property
    def L1_factor_priv(self) -> float:
        try:
            return self.constraints["w_priv_l1"]
        except KeyError:
            raise NotImplementedError(
                "Baseline model does not provide LUPI (L1) normalization constant. Expected l1 norm of LUPI model weights (e.g. w_priv)."
            ) from None
