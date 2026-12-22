from __future__ import annotations

import warnings
from pprint import pprint
from typing import Any, Dict, Optional, Tuple, Type

import numpy as np
from sklearn.base import is_classifier
from sklearn.exceptions import FitFailedWarning
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV, check_cv

from fri.model.base_initmodel import InitModel

warnings.filterwarnings(action="ignore", category=FitFailedWarning)


def _fit_candidate(
    model_template: Type[InitModel],
    base_params: Dict[str, Any],
    folds: Any,
    scorer: Any,
    refit_metric: Any,
    candidate_params: Dict[str, Any],
) -> list[float]:
    scores: list[float] = []
    for X_train, y_train, X_test, y_test in folds:
        params = dict(base_params)
        params.update(candidate_params)
        estimator = model_template(**params)
        try:
            estimator.fit(X_train, y_train)
            if scorer is None:
                score = estimator.score(X_test, y_test)
            elif isinstance(scorer, dict):
                score = scorer[refit_metric](estimator, X_test, y_test)
            else:
                score = scorer(estimator, X_test, y_test)
        except Exception:
            score = np.nan
        scores.append(float(score))
    return scores


def _find_best_model_fast(
    model_template: Type[InitModel],
    model: InitModel,
    hyperparameters: Dict[str, Any],
    data: Tuple[np.ndarray, np.ndarray],
    random_state: np.random.RandomState,
    n_iter: int,
    verbose: int,
    scorer: Any,
    refit_metric: Any,
) -> InitModel:
    X, y = data
    candidate_params = list(
        ParameterSampler(hyperparameters, n_iter=n_iter, random_state=random_state)
    )
    cv = check_cv(3, y, classifier=is_classifier(model))
    folds = []
    for train, test in cv.split(X, y):
        folds.append((X[train], y[train], X[test], y[test]))

    base_params = model.get_params()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        all_scores = [
            _fit_candidate(
                model_template,
                base_params,
                folds,
                scorer,
                refit_metric,
                params,
            )
            for params in candidate_params
        ]

    score_matrix = np.asarray(all_scores, dtype=float)
    means = score_matrix.mean(axis=1)
    if np.isnan(means).all():
        best_index = 0
    else:
        best_index = int(np.argmax(np.where(np.isnan(means), -np.inf, means)))
    best_params = candidate_params[best_index]
    final_params = dict(base_params)
    final_params.update(best_params)
    best_model = model_template(**final_params)
    best_model.fit(X, y)
    return best_model


def find_best_model(
    model_template: Type[InitModel],
    hyperparameters: Dict[str, Any],
    data: Tuple[np.ndarray, np.ndarray],
    random_state: np.random.RandomState,
    n_iter: int,
    n_jobs: int,
    verbose: int = 0,
    lupi_features: Optional[int] = None,
    kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[InitModel, float]:
    """
    Search function which wraps `sklearns`  `RandomizedSearchCV` function.
    We use distributions and parameters defined in the `model_template`.

    Parameters
    ----------
    model_template : InitModel
        A model template which is used to fit data.
    hyperparameters : dict
        Dictionary of hyperparameters.
    data : tuple
        Tuple of data (X,y)
    random_state : RandomState
        numpy RandomState object
    n_iter : int
        Amount of search samples.
    n_jobs : int
        Allows multiprocessing with `n_jobs` threads.
    verbose : int
        Allows verbose output when `verbose>0`.
    lupi_features : int
        Amount of lupi_features
    kwargs : dict
        Placeholder, dict to pass into fit functions.
    """
    if lupi_features is not None and lupi_features > 0:
        model = model_template(lupi_features=lupi_features)
    else:
        model = model_template()

    scorer, metric = model.make_scorer()
    refit: Any = True if scorer is None else metric

    X, y = data
    if n_jobs == 1:
        # Leaner equivalent of RandomizedSearchCV for the common serial case.
        # ParameterSampler consumes ``random_state`` in exactly the same order
        # as RandomizedSearchCV, keeping downstream probe sampling identical.
        best_model: InitModel = _find_best_model_fast(
            model_template,
            model,
            hyperparameters,
            data,
            random_state,
            n_iter,
            verbose,
            scorer,
            refit,
        )
        best_score = best_model.score(X, y)
    else:
        searcher = RandomizedSearchCV(
            model,
            hyperparameters,
            scoring=scorer,
            random_state=random_state,
            refit=refit,
            cv=3,
            n_iter=n_iter,
            n_jobs=n_jobs,
            error_score=np.nan,
            verbose=verbose,
        )

        # Ignore warnings for extremely bad model_state (when precision=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            searcher.fit(X, y)

        best_model = searcher.best_estimator_
        best_score = best_model.score(X, y)
    if verbose > 0:
        print("*" * 20, "Best found baseline model", "*" * 20)
        pprint(best_model)
        print("score: ", best_score)
        for k, v in best_model.constraints.items():
            pprint(f"{k}: {v}")
        for k, v in best_model.model_state.items():
            if hasattr(v, "shape"):
                pprint(f"{k}: shape {v.shape}")
            else:
                if "slack" in k:
                    continue
                pprint(f"{k}: {v}")
        print("*" * 30)
    return best_model, float(best_score)
