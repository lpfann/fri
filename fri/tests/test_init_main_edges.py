from __future__ import annotations

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from fri import FRI, ProblemName


@pytest.mark.parametrize(
    ("alias", "problem"),
    [
        ("classification", ProblemName.CLASSIFICATION),
        ("class", ProblemName.CLASSIFICATION),
        ("regression", ProblemName.REGRESSION),
        ("reg", ProblemName.REGRESSION),
        ("ordinalregression", ProblemName.ORDINALREGRESSION),
        ("ordreg", ProblemName.ORDINALREGRESSION),
        ("lupi_classification", ProblemName.LUPI_CLASSIFICATION),
        ("lupi_class", ProblemName.LUPI_CLASSIFICATION),
    ],
)
def test_string_problem_name_aliases(alias, problem):
    model = FRI(alias, random_state=0)
    assert model.problem_type is problem.value[0]


def test_problem_name_values_are_lists():
    assert isinstance(ProblemName.CLASSIFICATION.value, list)
    assert ProblemName.CLASSIFICATION.value[0] is not None


def test_unknown_problem_name_prints_choices(capsys):
    FRI("unknown", random_state=0)
    out = capsys.readouterr().out
    assert "not recognized" in out
    assert "classification" in out


def test_fri_score_unfitted_raises():
    model = FRI(ProblemName.CLASSIFICATION)
    with pytest.raises(NotFittedError):
        model.score(np.zeros((1, 1)), np.zeros(1))


def test_print_interval_with_class_unfitted():
    model = FRI(ProblemName.CLASSIFICATION)
    model.n_features_ = 0
    model.lupi_features_ = 0
    model.relevance_classes_string_ = []
    text = model.print_interval_with_class()
    assert "Model is not fitted." in text
    assert "Relevance bounds" in text
