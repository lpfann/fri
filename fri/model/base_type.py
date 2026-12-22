from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Type

import scipy.stats

if TYPE_CHECKING:
    from fri.model.base_cvxproblem import Relevance_CVXProblem
    from fri.model.base_initmodel import InitModel


class ProblemType(ABC):
    """
    Abstract base class for problem types in FRI.
    """

    def __init__(self, **kwargs: Any) -> None:
        """
        Initialize problem type.
        """

        self.chosen_parameters_: Dict[str, Any] = {}

        for p in self.parameters():
            if p in kwargs and kwargs[p] is not None:
                self.chosen_parameters_[p] = kwargs[p]

        self.relax_factors_: Dict[str, Any] = {}
        for p in self.relax_factors():
            if p in kwargs and kwargs[p] is not None:
                self.relax_factors_[p] = kwargs[p]

    @classmethod
    @abstractmethod
    def parameters(cls) -> List[str]:
        """
        Get parameters for this problem type.
        """
        raise NotImplementedError

    def get_chosen_parameter(self, p: str) -> Any:
        """
        Get chosen parameter value.
        """
        try:
            return [
                self.chosen_parameters_[p]
            ]  # We return list for param search function
        except KeyError:
            # # TODO: rewrite the parameter logic
            # # TODO: move this to subclass
            if p == "scaling_lupi_w":
                # return [0.1, 1, 10, 100, 1000]
                return scipy.stats.reciprocal(a=1e-15, b=1e10)
            # if p == "scaling_lupi_loss":
            #    # value 0>p<1 causes standard svm solution
            #    # p>1 encourages usage of lupi function
            #    return scipy.stats.reciprocal(a=1e-15, b=1e15)
            if p == "C":
                return scipy.stats.reciprocal(a=1e-5, b=1e5)
            if p == "epsilon":
                return [0, 0.001, 0.01, 0.1, 1, 10, 100]
            else:
                return scipy.stats.reciprocal(a=1e-10, b=1e10)

    def get_all_parameters(self) -> Dict[str, Any]:
        """
        Get all parameters.
        """
        return {p: self.get_chosen_parameter(p) for p in self.parameters()}

    @classmethod
    @abstractmethod
    def relax_factors(cls) -> List[str]:
        """
        Get relaxation factors.
        """
        raise NotImplementedError

    def get_chosen_relax_factors(self, p: str) -> float:
        """
        Get chosen relaxation factor.
        """
        try:
            factor = self.relax_factors_[p]
        except KeyError:
            try:
                factor = self.relax_factors_[p + "_slack"]
            except KeyError:
                factor = 0.1
        if factor < 0:
            raise ValueError("Slack Factor multiplier is positive!")
        return float(factor)

    def get_all_relax_factors(self) -> Dict[str, float]:
        """
        Get all relaxation factors.
        """
        return {p: self.get_chosen_relax_factors(p) for p in self.relax_factors()}

    @property
    @abstractmethod
    def get_initmodel_template(self) -> Type[InitModel]:
        """
        Get initial model template.
        """
        pass

    @property
    @abstractmethod
    def get_cvxproblem_template(self) -> Type[Relevance_CVXProblem]:
        """
        Get CVX problem template.
        """
        pass

    @abstractmethod
    def preprocessing(
        self, data: Any, lupi_features: Optional[int] = None, **kwargs: Any
    ) -> Any:
        """
        Preprocess data.
        """
        return data

    def postprocessing(self, bounds: Any) -> Any:
        """
        Postprocess bounds.
        """
        return bounds

    def get_relaxed_constraints(
        self, constraints: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Get relaxed constraints.
        """
        return {c: self.relax_constraint(c, v) for c, v in constraints.items()}

    def relax_constraint(self, key: str, value: float) -> float:
        """
        Relax a constraint.
        """
        return value * (1 + self.get_chosen_relax_factors(key))
