import pytest
from sklearn.utils import check_random_state

import fri
from fri import FRI, quick_generate


@pytest.fixture(scope="function")
def random_state():
    return check_random_state(1337)


@pytest.fixture()
def data(prob):
    return quick_generate(prob)


def test_normal_model(random_state):
    problem = fri.ProblemName.CLASSIFICATION
    model = FRI(problem, random_state=random_state)

    X, y = quick_generate(problem, random_state=random_state, n_features=5)

    model.fit(X, y)

    allrel_prediction = model.allrel_prediction_
    assert allrel_prediction is not None
    assert len(allrel_prediction) == X.shape[1]

    groups, _ = model.get_grouping()
    print(groups)
    assert len(groups) == X.shape[1]
