from __future__ import annotations

import contextlib
import logging
from enum import Enum
from typing import Any, List, Optional, Union, cast

import arfs_gen
from arfs_gen import (
    genClassificationData,
    genOrdinalRegressionData,
    genRegressionData,
)
from importlib_metadata import version

import fri.model
from fri.main import FRIBase
from fri.plot import plot_intervals

with contextlib.suppress(Exception):
    __version__ = version(__name__)

logging.basicConfig(level=logging.INFO)


class ProblemName(Enum):
    """
    Enum which contains usable models for which feature relevance intervals can be computed in :func:`~FRI`.
    Values of enums contains class of model and data generation method found in external library `arfs_gen`.
    """

    CLASSIFICATION = cast(
        List[Any], [fri.model.Classification, arfs_gen.ProblemName.CLASSIFICATION]
    )
    REGRESSION = cast(
        List[Any], [fri.model.Regression, arfs_gen.ProblemName.REGRESSION]
    )
    ORDINALREGRESSION = cast(
        List[Any],
        [fri.model.OrdinalRegression, arfs_gen.ProblemName.ORDINALREGRESSION],
    )
    LUPI_CLASSIFICATION = cast(
        List[Any],
        [fri.model.LUPI_Classification, arfs_gen.ProblemName.LUPI_CLASSIFICATION],
    )
    LUPI_REGRESSION = cast(
        List[Any],
        [fri.model.LUPI_Regression, arfs_gen.ProblemName.LUPI_REGRESSION],
    )
    LUPI_ORDREGRESSION = cast(
        List[Any],
        [fri.model.LUPI_OrdinalRegression, arfs_gen.ProblemName.LUPI_ORDREGRESSION],
    )


ProblemSpec = List[Any]

NORMAL_MODELS: List[ProblemName] = [
    ProblemName.CLASSIFICATION,
    ProblemName.REGRESSION,
    ProblemName.ORDINALREGRESSION,
]
LUPI_MODELS: List[ProblemName] = [
    ProblemName.LUPI_CLASSIFICATION,
    ProblemName.LUPI_REGRESSION,
    ProblemName.LUPI_ORDREGRESSION,
]


def quick_generate(problemtype: ProblemName, **kwargs: Any) -> Any:
    "Overwrite arfs_gen method to handle different format of problemtype in fri"
    return arfs_gen.quick_generate(problemtype.value[1], **kwargs)


def genLupiData(problemname: ProblemName, **kwargs: Any) -> Any:
    "Overwrite arfs_gen method to handle different format of problemtype in fri"
    return arfs_gen.genLupiData(problemname.value[1], **kwargs)


class FRI(FRIBase):
    """
    Main class to use FRI in programatic fashion following the scikit-learn paradigm.
    """

    def __init__(
        self,
        problemName: Optional[Union[ProblemName, str]],
        random_state: Any = None,
        n_jobs: int = 1,
        verbose: int = 0,
        n_param_search: int = 10,
        n_probe_features: int = 20,
        w_l1_slack: float = 0.001,
        loss_slack: float = 0.001,
        normalize: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Main class to use `FRI` in programatic fashion following the scikit-learn paradigm.

        Parameters
        ----------
        problemName: `ProblemName` or str
            Type of Problem as enum value or explicit string (e.g. "classification")
        random_state: object or int
            Random state object or int
        n_jobs: int or None
            Number of threads or -1 for automatic.
        verbose: int
            Verbosity if >0
        n_param_search: int
            Number of parameter samples in random search for hyperparameters.
        n_probe_features: int
            Number of probes to generate to improve feature selection.
        w_l1_slack: float
            Allow deviation from optimal L1 norm.
        loss_slack: float
            Allow deviation of loss.
        normalize: boolean
            Normalize relevace bounds to range of [0,1] depending on L1 norm.

        """
        self.problemName = problemName

        problemtype: Optional[ProblemSpec] = None
        if isinstance(problemName, ProblemName):
            problemtype = problemName.value
        else:
            if problemName == "classification" or problemName == "class":
                problemtype = ProblemName.CLASSIFICATION.value
            elif problemName == "regression" or problemName == "reg":
                problemtype = ProblemName.REGRESSION.value
            elif problemName == "ordinalregression" or problemName == "ordreg":
                problemtype = ProblemName.ORDINALREGRESSION.value
            elif problemName == "lupi_classification" or problemName == "lupi_class":
                problemtype = ProblemName.LUPI_CLASSIFICATION.value

        if problemtype is None:
            names = [enum.name.lower() for enum in ProblemName]
            print(
                f"Parameter 'problemName' was not recognized or unset. Try one of {names}."
            )
        else:
            problem_class = problemtype[0]
            super().__init__(
                problem_class,
                random_state=random_state,
                n_jobs=n_jobs,
                verbose=verbose,
                n_param_search=n_param_search,
                n_probe_features=n_probe_features,
                w_l1_slack=w_l1_slack,
                loss_slack=loss_slack,
                normalize=normalize,
                **kwargs,
            )


__all__ = [
    "FRI",
    "LUPI_MODELS",
    "NORMAL_MODELS",
    "ProblemName",
    "genClassificationData",
    "genLupiData",
    "genOrdinalRegressionData",
    "genRegressionData",
    "plot_intervals",
    "quick_generate",
]
