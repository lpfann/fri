from __future__ import annotations

from typing import Sequence, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.cluster.hierarchy import linkage

from fri.main import FRIBase
from fri.plot import (
    plot_dendrogram_and_intervals,
    plot_intervals,
    plot_lupi_intervals,
    plot_relevance_bars,
    plotIntervals,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class _FakeModel:
    def __init__(self, interval=None, classes=None, lupi_features=0):
        self.interval_ = interval
        self.relevance_classes_ = classes
        self.lupi_features_ = lupi_features


def test_plot_relevance_bars_variants(tmp_path):
    _fig, ax = plt.subplots()
    ranges = np.array([[0.0, 0.0], [0.2, 0.8], [0.1, 0.5]])
    bars = plot_relevance_bars(ax, ranges.copy(), ticklabels=None, classes=None)
    assert len(bars) == 3
    assert ax.get_ylabel() == "relevance"
    assert ax.get_xlabel() == "feature"

    fig2 = plotIntervals(
        ranges.copy(),
        ticklabels=["a", "b", "c"],
        invert=True,
        classes=np.array([0, 1, 2]),
    )
    assert fig2 is not None
    axes = fig2.axes
    assert len(axes[0].get_legend().legend_handles) == 3
    labels = [t.get_text() for t in axes[0].get_xticklabels()]
    assert labels == ["a - 1", "b - 2", "c - 3"]
    fig2.savefig(tmp_path / "intervals.png")
    assert (tmp_path / "intervals.png").exists()

    ax3 = plt.figure().add_subplot(111)
    plot_relevance_bars(
        ax3,
        ranges.copy(),
        ticklabels=["a", "b", "c"],
        classes=np.array([0, 1, 2]),
        numbering=False,
    )
    labels = [t.get_text() for t in ax3.get_xticklabels()]
    assert labels == ["a", "b", "c"]


def test_plot_dendrogram_and_intervals():
    intervals = np.array(
        [[0.0, 0.2], [0.1, 0.4], [0.2, 0.6], [0.3, 0.8]],
    )
    points = np.array([[0.0, 1.0], [0.1, 0.9], [1.0, 0.0], [0.9, 0.1]])
    link = linkage(points, method="single")

    fig = plot_dendrogram_and_intervals(intervals, link)
    assert fig is not None

    fig2 = plot_dendrogram_and_intervals(
        intervals,
        link,
        ticklabels=cast(Sequence[str], np.array(["f0", "f1", "f2", "f3"])),
        classes=np.array([0, 1, 2, 0]),
        tick_rotation=45,
    )
    assert fig2 is not None


def test_plot_intervals_model_paths(capsys):
    model = _FakeModel(
        interval=np.array([[0.1, 0.9], [0.0, 0.2]]),
        classes=np.array([2, 1]),
    )
    plot_intervals(cast(FRIBase, model), ticklabels=["x", "y"])
    assert len(plt.get_fignums()) == 1

    unfitted = _FakeModel(interval=None)
    plot_intervals(cast(FRIBase, unfitted))
    assert "Intervals not computed" in capsys.readouterr().out


def test_plot_lupi_intervals(capsys):
    interval = np.array(
        [[0.1, 0.9], [0.0, 0.2], [0.3, 0.4], [0.0, 0.0]],
    )
    classes = np.array([2, 1, 2, 0])
    model = _FakeModel(interval=interval, classes=classes, lupi_features=2)
    plot_lupi_intervals(
        cast(FRIBase, model),
        ticklabels=["x0", "x1"],
        lupi_ticklabels=["p0", "p1"],
    )
    assert len(plt.get_fignums()) == 2

    unfitted = _FakeModel(interval=None)
    plot_lupi_intervals(cast(FRIBase, unfitted))
    assert "Intervals not computed" in capsys.readouterr().out
