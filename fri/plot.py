# matplotlib.use("TkAgg")
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional, Tuple, cast

import matplotlib.cm as cm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram

if TYPE_CHECKING:
    from fri.main import FRIBase

# Get a color for each relevance type
color_palette_3 = cm.Set1([0, 1, 2], alpha=0.8)


def plot_relevance_bars(
    ax: Any,
    ranges: np.ndarray,
    ticklabels: Optional[Sequence[str]] = None,
    classes: Optional[Any] = None,
    numbering: bool = True,
    tick_rotation: int = 30,
) -> Any:
    """

    Parameters
    ----------
    ax:
        axis which the bars get drawn on
    ranges:
        the 2d array of floating values determining the lower and upper bounds of the bars
    ticklabels: (optional)
        labels for each feature
    classes: (optional)
        relevance class for each feature, determines color
    numbering: bool
        Add feature index when using ticklabels
    tick_rotation:  int
        Amonut of rotation of ticklabels for easier readability.


    """
    N = len(ranges)

    # Ticklabels
    if ticklabels is None:
        ticks: Any = np.arange(N) + 1
    else:
        ticks = list(ticklabels)
        if numbering:
            for i in range(N):
                ticks[i] += f" - {i + 1}"

    # Interval sizes
    ind = np.arange(N) + 1
    width = 0.6
    upper_vals = ranges[:, 1]
    lower_vals = ranges[:, 0]
    height = upper_vals - lower_vals
    # Minimal height to make very small intervals visible
    height[height < 0.001] = 0.001

    # Bar colors
    if classes is None:
        new_classes = np.zeros(N).astype(int)
        color = [color_palette_3[c.astype(int)] for c in new_classes]
    else:
        color = [color_palette_3[c.astype(int)] for c in classes]

    # Plot the bars
    bars = ax.bar(
        ind,
        height,
        width,
        bottom=lower_vals,
        tick_label=ticks,
        align="center",
        edgecolor=["black"] * N,
        linewidth=1.3,
        color=color,
    )

    ax.set_xticklabels(ticks)
    if ticklabels is not None:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=tick_rotation, ha="right")
    # ax.tick_params(rotation="auto")
    # Limit the y range to 0,1 or 0,L1
    ax.set_ylim([0, max(ranges[:, 1]) * 1.1])

    ax.set_ylabel("relevance")
    ax.set_xlabel("feature")

    if classes is not None:
        relevance_classes = ["Irrelevant", "Weakly relevant", "Strongly relevant"]
        patches = []
        for i, rc in enumerate(relevance_classes):
            patch = mpatches.Patch(color=color_palette_3[i], label=rc)
            patches.append(patch)

        ax.legend(handles=patches)

    return bars


def plotIntervals(
    ranges: np.ndarray,
    ticklabels: Optional[Sequence[str]] = None,
    invert: bool = False,
    classes: Optional[Any] = None,
) -> Any:
    # Figure Parameters
    fig = plt.figure()
    ax = fig.add_subplot(111)

    plot_relevance_bars(ax, ranges, ticklabels=ticklabels, classes=classes)
    fig.autofmt_xdate()
    # Invert the xaxis for cases in which the comparison with other tools
    if invert:
        plt.gca().invert_xaxis()
    return fig


def plot_dendrogram_and_intervals(
    intervals: np.ndarray,
    linkage: np.ndarray,
    figsize: Tuple[float, float] = (13, 7),
    ticklabels: Optional[Sequence[str]] = None,
    classes: Optional[Any] = None,
    **kwargs: Any,
) -> Any:
    fig, (ax2, ax) = plt.subplots(2, 1, figsize=figsize)
    # Top dendrogram plot
    d = dendrogram(
        linkage,
        color_threshold=0,
        leaf_rotation=0.0,  # rotates the x axis labels
        leaf_font_size=12.0,  # font size for the x axis labels
        ax=ax2,
    )
    # Get index determined through linkage method and dendrogram
    rearranged_index = d["leaves"]
    ranges = intervals[rearranged_index]

    if ticklabels is None:
        ticks: Any = np.array(rearranged_index)
        ticks += 1  # Index starting at 1
    else:
        ticks = list(ticklabels[rearranged_index])
        for i in range(len(intervals)):
            ticks[i] += f" - {rearranged_index[i] + 1}"

    plot_relevance_bars(
        ax,
        ranges,
        ticklabels=ticks,
        classes=classes[rearranged_index] if classes is not None else None,
        numbering=False,
        **kwargs,
    )
    fig.subplots_adjust(hspace=0)
    ax.margins(x=0)
    ax2.set_xticks([])
    ax2.margins(x=0)
    plt.tight_layout()

    return fig


def plot_intervals(model: FRIBase, ticklabels: Optional[Sequence[str]] = None) -> None:
    """Plot the relevance intervals.

    Parameters
    ----------
    model : FRI model
        Needs to be fitted before.
    ticklabels : list of str, optional
        Strs for ticklabels on x-axis (features)
    """
    if model.interval_ is not None:
        plotIntervals(
            model.interval_, ticklabels=ticklabels, classes=model.relevance_classes_
        )
    else:
        print("Intervals not computed. Try running fit() function first.")


def plot_lupi_intervals(
    model: FRIBase,
    ticklabels: Optional[Sequence[str]] = None,
    lupi_ticklabels: Optional[Sequence[str]] = None,
) -> None:
    """Plot the relevance intervals.

    Parameters
    ----------
    model : FRI model
        Needs to be fitted before.
    ticklabels : list of str, optional
        Strs for ticklabels on x-axis (features)
    lupi_ticklabels : list of str, optional
        Strs for lupi ticklabels on x-axis (lupi features)
    """
    interval = cast(np.ndarray, model.interval_)
    relevance_classes = cast(np.ndarray, model.relevance_classes_)
    n_features = interval.shape[0] - model.lupi_features_
    data_interval_ = interval[0:n_features, :]
    lupi_interval_ = interval[n_features:, :]

    data_relevance_classes_ = relevance_classes[0:n_features]
    lupi_relevance_classes_ = relevance_classes[n_features:]

    if model.interval_ is not None:
        plotIntervals(
            data_interval_, ticklabels=ticklabels, classes=data_relevance_classes_
        )
        plotIntervals(
            lupi_interval_, ticklabels=lupi_ticklabels, classes=lupi_relevance_classes_
        )
    else:
        print(
            "Intervals not computed. Try running fit() function first."
        )  # pragma: no cover


#
# def interactive_scatter_embed(embedding, mode="markers", txt=None):
#     # TODO: extend method
#     import plotly.graph_objs as go
#     from plotly.offline import init_notebook_mode, iplot
#     init_notebook_mode(connected=True)
#     # Create a trace
#     trace = go.Scatter(
#         x=embedding[:, 0],
#         y=embedding[:, 1],
#         mode=mode,
#         text=txt if mode is "text" else None
#     )
#
#     data = [trace]
#
#     # Plot and embed in ipython notebook!
#     iplot(data)
