"""Tests for calibration metrics."""

from __future__ import annotations

import numpy as np
import pytest

from winference import (
    brier_score,
    expected_calibration_error,
    log_loss,
    reliability_diagram,
)
from winference.calibration import compare_calibration


class TestExpectedCalibrationError:
    def test_perfect_calibration_zero_ece(self) -> None:
        predicted = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        observed = np.array([0, 0, 1, 1, 1])
        ece = expected_calibration_error(predicted, observed, n_bins=5)
        assert ece < 0.3

    def test_ece_in_range(self) -> None:
        predicted = np.random.rand(100)
        observed = np.random.randint(0, 2, 100).astype(float)
        ece = expected_calibration_error(predicted, observed)
        assert 0 <= ece <= 1

    def test_ece_zero_for_trivial_case(self) -> None:
        predicted = np.array([0.5, 0.5, 0.5, 0.5])
        observed = np.array([0.0, 0.0, 1.0, 1.0])
        ece = expected_calibration_error(predicted, observed, n_bins=2)
        assert ece == pytest.approx(0.0, abs=0.01)


class TestBrierScore:
    def test_perfect_predictions_zero_brier(self) -> None:
        predicted = np.array([0.0, 0.0, 1.0, 1.0])
        observed = np.array([0, 0, 1, 1])
        bs = brier_score(predicted, observed)
        assert bs == pytest.approx(0.0)

    def test_worst_case_brier(self) -> None:
        predicted = np.array([1.0, 1.0, 0.0, 0.0])
        observed = np.array([0, 0, 1, 1])
        bs = brier_score(predicted, observed)
        assert bs == pytest.approx(1.0)

    def test_random_guessing_brier(self) -> None:
        predicted = np.full(1000, 0.5)
        observed = np.random.randint(0, 2, 1000).astype(float)
        bs = brier_score(predicted, observed)
        assert bs == pytest.approx(0.25, abs=0.05)


class TestLogLoss:
    def test_log_loss_positive(self) -> None:
        predicted = np.array([0.7, 0.3, 0.8])
        observed = np.array([1, 0, 1])
        ll = log_loss(predicted, observed)
        assert ll > 0

    def test_perfect_predictions_low_log_loss(self) -> None:
        predicted = np.array([0.999, 0.001, 0.999])
        observed = np.array([1, 0, 1])
        ll = log_loss(predicted, observed)
        assert ll < 0.01

    def test_log_loss_handles_clipping(self) -> None:
        predicted = np.array([0.0, 1.0])
        observed = np.array([0, 1])
        ll = log_loss(predicted, observed)
        assert np.isfinite(ll)


class TestReliabilityDiagram:
    def test_returns_dict_with_keys(self) -> None:
        predicted = np.random.rand(100)
        observed = np.random.randint(0, 2, 100).astype(float)
        result = reliability_diagram(predicted, observed)
        assert "bin_midpoints" in result
        assert "bin_accuracy" in result
        assert "bin_counts" in result
        assert "ece" in result

    def test_bin_midpoints_count(self) -> None:
        predicted = np.random.rand(100)
        observed = np.random.randint(0, 2, 100).astype(float)
        result = reliability_diagram(predicted, observed, n_bins=5)
        assert len(result["bin_midpoints"]) == 5

    def test_bin_counts_sum_to_n(self) -> None:
        n = 100
        predicted = np.random.rand(n)
        observed = np.random.randint(0, 2, n).astype(float)
        result = reliability_diagram(predicted, observed)
        assert result["bin_counts"].sum() == n


class TestCompareCalibration:
    def test_returns_dict_of_dicts(self) -> None:
        observed = np.array([1, 0, 1, 0, 1])
        methods = {
            "method_a": np.array([0.8, 0.2, 0.9, 0.1, 0.7]),
            "method_b": np.array([0.6, 0.4, 0.6, 0.4, 0.5]),
        }
        result = compare_calibration(methods, observed)
        assert "method_a" in result
        assert "method_b" in result
        assert "ece" in result["method_a"]
        assert "brier" in result["method_a"]
        assert "logloss" in result["method_a"]


class TestWithFixtures:
    def test_calibration_on_transitive_data(self, transitive_data: dict) -> None:
        from winference import BradleyTerry

        models = transitive_data["models"]
        comparisons = transitive_data["comparisons"]

        bt = BradleyTerry(models)
        bt.fit(comparisons)

        predicted = bt.predicted_win_rates(comparisons)
        observed = np.array([float(w) for _, _, w in comparisons])

        ece = expected_calibration_error(predicted, observed)
        bs = brier_score(predicted, observed)

        assert ece < 0.2
        assert bs < 0.3


@pytest.mark.parametrize(
    ("probability", "gap", "brier"),
    [(0.62, 0.0, 0.2356), (0.90, 0.28, 0.314), (1.0, 0.38, 0.38)],
)
def test_same_favorite_different_forecasts(probability, gap, brier):
    outcomes = np.repeat([1, 0], [62, 38])
    forecasts = np.full(100, probability)
    assert np.mean((forecasts > 0.5) == outcomes) == pytest.approx(0.62)
    assert expected_calibration_error(forecasts, outcomes) == pytest.approx(gap)
    assert brier_score(forecasts, outcomes) == pytest.approx(brier)
    result = reliability_diagram(forecasts, outcomes)
    assert result["bin_counts"].sum() == 100
    assert result["ece"] == pytest.approx(gap)


def test_plot_uses_actual_forecasts_including_both_endpoints():
    from matplotlib.figure import Figure

    ax = Figure().subplots()
    result = reliability_diagram(
        np.array([0.0, 0.5, 0.75, 1.0]), np.array([1, 0, 1, 0]), n_bins=4, ax=ax
    )
    np.testing.assert_array_equal(result["bin_counts"], [1, 0, 1, 2])
    np.testing.assert_allclose(result["bin_predicted"], [0, np.nan, 0.5, 0.875])
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0, 0.5, 0.875])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [1, 0, 0.5])
    assert result["ece"] == pytest.approx((1 + 0.5 + 2 * 0.375) / 4)


@pytest.mark.parametrize(
    "metric", [expected_calibration_error, reliability_diagram, brier_score, log_loss]
)
@pytest.mark.parametrize(
    ("forecast", "outcome"),
    [
        ([], []),
        ([np.nan], [0]),
        ([0.9], [2]),
        ([1.1], [0]),
        ([0.1, 0.2], [0]),
        ([[0.1]], [0]),
    ],
)
def test_invalid_forecasts_or_outcomes(metric, forecast, outcome):
    with pytest.raises(ValueError, match=r"predicted|observed"):
        metric(np.asarray(forecast), np.asarray(outcome))


@pytest.mark.parametrize("n_bins", [0, -1, 0.5, True])
def test_invalid_bin_count(n_bins):
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error(np.array([0.5]), np.array([0]), n_bins=n_bins)


def test_method_label_cannot_hide_reference_line():
    from matplotlib.figure import Figure

    ax = Figure().subplots()
    for label in ("Perfect baseline", "Perfect candidate"):
        reliability_diagram(np.array([0.75]), np.array([1]), ax=ax, label=label)
    assert [line.get_label() for line in ax.lines].count("Perfect") == 1
