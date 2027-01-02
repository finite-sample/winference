"""Calibration metrics for pairwise win rate predictions.

When your model says "A beats B with probability 0.65", does A actually
win 65% of the time?  These tools check.
"""

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import binned_statistic

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _check_inputs(
    predicted: NDArray[np.float64], observed: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(observed, dtype=float)
    if p.ndim != 1 or not p.size or p.shape != y.shape:
        msg = "predicted and observed must be nonempty vectors of equal length"
        raise ValueError(msg)
    if not np.all((p >= 0) & (p <= 1)):
        msg = "predicted probabilities must lie in [0, 1]"
        raise ValueError(msg)
    if not np.all((y == 0) | (y == 1)):
        msg = "observed outcomes must be 0 or 1"
        raise ValueError(msg)
    return p, y


def _calibration_bins(
    predicted: NDArray[np.float64], observed: NDArray[np.float64], n_bins: int
) -> dict[str, Any]:
    p, y = _check_inputs(predicted, observed)
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, (int, np.integer))
        or n_bins < 1
    ):
        msg = "n_bins must be a positive integer"
        raise ValueError(msg)
    # SciPy includes 1 in the last bin and keeps empty bins in the result.
    means, edges, indices = binned_statistic(
        p, [p, y], statistic="mean", bins=n_bins, range=(0.0, 1.0)
    )
    counts = np.bincount(indices, minlength=n_bins + 1)[1:]
    used = counts > 0
    gap = np.abs(means[0, used] - means[1, used])
    return {
        "bin_midpoints": (edges[:-1] + edges[1:]) / 2,
        "bin_predicted": means[0],
        "bin_accuracy": means[1],
        "bin_counts": counts,
        "ece": float(np.average(gap, weights=counts[used])),
    }


def expected_calibration_error(
    predicted: NDArray[np.float64],
    observed: NDArray[np.float64],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE).

    Args:
        predicted: Array of predicted win probabilities, shape (n,).
        observed: Array of binary outcomes (0 or 1), shape (n,).
        n_bins: Number of bins for grouping predictions.

    Returns:
        Weighted average ``|predicted - observed|`` across bins.
    """
    return _calibration_bins(predicted, observed, n_bins)["ece"]


def brier_score(
    predicted: NDArray[np.float64],
    observed: NDArray[np.float64],
) -> float:
    """Brier score: mean squared error of probability predictions.

    Lower is better. Zero requires predicting every outcome with certainty
    and getting every one right. A constant forecast of 0.5 scores 0.25.
    """
    predicted, observed = _check_inputs(predicted, observed)
    return float(np.mean((predicted - observed) ** 2))


def log_loss(
    predicted: NDArray[np.float64],
    observed: NDArray[np.float64],
) -> float:
    """Binary cross-entropy loss.  Lower is better."""
    predicted, observed = _check_inputs(predicted, observed)
    predicted = np.clip(predicted, 1e-10, 1 - 1e-10)
    return float(
        -np.mean(observed * np.log(predicted) + (1 - observed) * np.log(1 - predicted))
    )


def reliability_diagram(
    predicted: NDArray[np.float64],
    observed: NDArray[np.float64],
    n_bins: int = 10,
    ax: Any = None,
    label: str = "",
    color: str | None = None,
) -> dict[str, Any]:
    """Reliability diagram data and optional plot.

    Args:
        predicted: Array of predicted probabilities.
        observed: Array of binary outcomes.
        n_bins: Number of bins.
        ax: Matplotlib Axes. If provided, plot on it.
        label: Label for the legend.
        color: Color for the plot line.

    Returns:
        Bin centers (bin_midpoints), mean forecast (bin_predicted), win rate
        (bin_accuracy), count (bin_counts), and expected calibration error (ece).
        The plot uses mean forecasts. Empty bins have NaN means and rates.
    """
    result = _calibration_bins(predicted, observed, n_bins)

    if ax is not None:
        _plot_reliability(ax, result, label, color)

    return result


def _plot_reliability(
    ax: Any, result: dict[str, Any], label: str, color: str | None
) -> None:
    forecast = result["bin_predicted"]
    acc = result["bin_accuracy"]
    mask = ~np.isnan(acc)
    lbl = f"{label} (ECE={result['ece']:.3f})" if label else f"ECE={result['ece']:.3f}"
    ax.plot(forecast[mask], acc[mask], "o-", label=lbl, color=color, markersize=5)
    existing_labels = [line.get_label() for line in ax.get_lines()]
    if "Perfect" not in existing_labels:
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect")
    ax.set_xlabel("Predicted win probability")
    ax.set_ylabel("Observed win rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8)
    ax.set_aspect("equal")


def compare_calibration(
    methods: dict[str, NDArray[np.float64]],
    observed: NDArray[np.float64],
    n_bins: int = 10,
) -> dict[str, dict[str, float]]:
    """Compare calibration across multiple prediction methods.

    Args:
        methods: Dict mapping method name to predicted probabilities.
        observed: Binary outcomes.
        n_bins: Number of bins for ECE calculation.

    Returns:
        Dict of {name: {ece, brier, logloss}}.
    """
    results: dict[str, dict[str, float]] = {}
    for name, pred in methods.items():
        results[name] = {
            "ece": expected_calibration_error(pred, observed, n_bins),
            "brier": brier_score(pred, observed),
            "logloss": log_loss(pred, observed),
        }
    return results
