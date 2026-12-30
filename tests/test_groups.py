"""Tests for GroupTest and GroupCalibrator."""

from __future__ import annotations

import pytest
from scipy import stats

from winference import GroupCalibrator, GroupTest


class TestGroupTestInit:
    def test_init_stores_models_and_groups(self) -> None:
        gt = GroupTest(models=["A", "B"], groups=["math", "coding"])
        assert gt.models == ["A", "B"]
        assert gt.groups == ["math", "coding"]
        assert gt.n_models == 2
        assert gt.n_groups == 2

    def test_init_not_fitted(self) -> None:
        gt = GroupTest(models=["A", "B"], groups=["x"])
        assert gt.bt_null is None


class TestGroupTestFit:
    def test_fit_returns_self(self) -> None:
        gt = GroupTest(models=["A", "B"], groups=["x"])
        comparisons = [("A", "B", True), ("A", "B", False)]
        group_labels = ["x", "x"]
        result = gt.fit(comparisons, group_labels)
        assert result is gt

    def test_fit_sets_null_model(self) -> None:
        gt = GroupTest(models=["A", "B"], groups=["x"])
        comparisons = [("A", "B", True)] * 10
        group_labels = ["x"] * 10
        gt.fit(comparisons, group_labels)
        assert gt.bt_null is not None
        assert gt.bt_null._fitted

    def test_fit_creates_per_group_models(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x", "y"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 5
        group_labels = ["x", "x", "x", "y", "y", "y"] * 2 + ["x", "x", "x"]
        gt.fit(comparisons, group_labels)
        assert len(gt.bt_per_group) > 0

    def test_raises_on_length_mismatch(self) -> None:
        gt = GroupTest(models=["A", "B"], groups=["x"])
        with pytest.raises(ValueError, match="same length"):
            gt.fit([("A", "B", True)], ["x", "y"])


class TestGroupTestResult:
    def test_raises_before_fit(self) -> None:
        gt = GroupTest(models=["A", "B"], groups=["x"])
        with pytest.raises(RuntimeError):
            gt.test_result()

    def test_result_has_required_keys(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x", "y"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 10
        group_labels = ["x"] * 15 + ["y"] * 15
        gt.fit(comparisons, group_labels)
        result = gt.test_result()
        assert result._fields == ("win_rates", "ranking_fit", "group_rankings")
        for check in result:
            assert check._fields == ("statistic", "df", "p_value", "min_expected")

    def test_statistic_nonnegative(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x", "y"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 10
        group_labels = ["x"] * 15 + ["y"] * 15
        gt.fit(comparisons, group_labels)
        result = gt.test_result()
        assert all(check.statistic >= 0 for check in result)

    def test_p_value_in_range(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x", "y"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 10
        group_labels = ["x"] * 15 + ["y"] * 15
        gt.fit(comparisons, group_labels)
        result = gt.test_result()
        assert [check.df for check in result] == [3, 2, 2]
        assert all(0 <= check.p_value <= 1 for check in result)


class TestPerGroupStrengths:
    def test_returns_dict(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x", "y"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 10
        group_labels = ["x"] * 15 + ["y"] * 15
        gt.fit(comparisons, group_labels)
        strengths = gt.per_group_strengths()
        assert isinstance(strengths, dict)


class TestGroupCalibratorInit:
    def test_raises_on_unfitted_group_test(self) -> None:
        gt = GroupTest(models=["A", "B"], groups=["x"])
        with pytest.raises(RuntimeError):
            GroupCalibrator(gt)

    def test_init_with_fitted_group_test(self) -> None:
        gt = GroupTest(models=["A", "B"], groups=["x"])
        gt.fit([("A", "B", True)] * 10, ["x"] * 10)
        gc = GroupCalibrator(gt)
        assert gc.gt is gt


class TestGroupCalibratorWinProbability:
    def test_probability_in_range(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x", "y"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 10
        group_labels = ["x"] * 15 + ["y"] * 15
        gt.fit(comparisons, group_labels)
        gc = GroupCalibrator(gt)
        p = gc.win_probability("A", "B")
        assert 0 <= p <= 1

    def test_custom_distribution(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x", "y"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 10
        group_labels = ["x"] * 15 + ["y"] * 15
        gt.fit(comparisons, group_labels)
        gc = GroupCalibrator(gt)
        p = gc.win_probability("A", "B", target_distribution={"x": 0.8, "y": 0.2})
        assert 0 <= p <= 1


class TestGroupCalibratorWinProbabilityMatrix:
    def test_shape(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 10
        group_labels = ["x"] * 30
        gt.fit(comparisons, group_labels)
        gc = GroupCalibrator(gt)
        W = gc.win_probability_matrix()
        assert W.shape == (3, 3)


class TestSensitivityAnalysis:
    def test_returns_dict_with_stats(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x", "y"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 10
        group_labels = ["x"] * 15 + ["y"] * 15
        gt.fit(comparisons, group_labels)
        gc = GroupCalibrator(gt)
        result = gc.sensitivity_analysis("A", "B", n_draws=100)
        assert "mean" in result
        assert "std" in result
        assert "min" in result
        assert "max" in result

    def test_single_group_no_variation(self) -> None:
        gt = GroupTest(models=["A", "B", "C"], groups=["x"])
        comparisons = [("A", "B", True), ("B", "C", True), ("A", "C", True)] * 10
        group_labels = ["x"] * 30
        gt.fit(comparisons, group_labels)
        gc = GroupCalibrator(gt)
        result = gc.sensitivity_analysis("A", "B")
        assert result["std"] == 0.0


class TestWithFixtures:
    def test_heterogeneous_data_rejects_null(self, heterogeneous_data: dict) -> None:
        models = heterogeneous_data["models"]
        comparisons = heterogeneous_data["comparisons"]
        categories = heterogeneous_data["categories"]
        groups = sorted(set(categories))

        gt = GroupTest(models, groups)
        gt.fit(comparisons, categories)
        result = gt.test_result()

        assert result.win_rates.p_value < 0.05
        assert result.group_rankings.p_value < 0.05

    def test_llm_arena_heterogeneity(self, llm_arena_data: dict) -> None:
        models = llm_arena_data["models"]
        comparisons = llm_arena_data["comparisons"]
        categories = llm_arena_data["categories"]
        groups = sorted(set(categories))

        gt = GroupTest(models, groups)
        gt.fit(comparisons, categories)
        result = gt.test_result()

        assert result.win_rates.p_value < 0.05
        assert result.group_rankings.p_value < 0.05


@pytest.mark.parametrize(("extra_groups", "expected_df"), [(0, 1), (1, 1), (2, 2)])
def test_only_repeated_strength_contrasts_add_df(extra_groups, expected_df):
    """An A-C comparison in only one group adds no testable difference."""
    rows = [("A", "B", i < wins) for wins in (58, 42) for i in range(100)]
    labels = ["x"] * 100 + ["y"] * 100
    for group in ["x", "y"][:extra_groups]:
        rows.extend(("A", "C", i < 50) for i in range(100))
        labels.extend([group] * 100)
    models = list("ABC" if extra_groups else "AB")
    result = (
        GroupTest(models, ["x", "y"]).fit(rows, labels).test_result().group_rankings
    )
    assert result.statistic == pytest.approx(5.1420721471)
    assert result.df == expected_df
    assert result.p_value == pytest.approx(
        0.0233527585 if expected_df == 1 else 0.0764562900
    )


def test_disjoint_comparisons_have_no_common_contrast():
    rows = [("A", "B", i < 60) for i in range(100)]
    rows += [("C", "D", i < 30) for i in range(100)]
    fit = GroupTest(list("ABCD"), ["x", "y"])
    result = fit.fit(rows, ["x"] * 100 + ["y"] * 100).test_result()
    for check in result:
        assert check == (0.0, 0, None, None)


def test_unobserved_models_do_not_exclude_small_groups():
    rows = [("A", "B", i < wins) for wins in (2, 1) for i in range(3)]
    fit = GroupTest(list("ABCD"), ["x", "y", "unused"])
    fit.fit(rows, ["x"] * 3 + ["y"] * 3)
    result = fit.test_result()
    assert result.group_rankings.df == 1
    assert result.group_rankings.statistic == pytest.approx(0.6795961472)
    rows.clear()
    assert fit.test_result() == result


def test_unknown_group_is_rejected():
    with pytest.raises(ValueError, match="unknown group"):
        GroupTest(["A", "B"], ["x"]).fit([("A", "B", True)], ["y"])


@pytest.mark.parametrize("reg", [-1.0, float("nan"), float("inf")])
def test_invalid_regularization(reg):
    with pytest.raises(ValueError, match="Regularization"):
        GroupTest(["A", "B"], ["x"]).fit([("A", "B", True)], ["x"], reg=reg)


def _fit(cells):
    """Fit from {(group, pair): (wins, comparisons)}."""
    rows, labels = [], []
    for (group, (a, b)), (wins, n) in cells.items():
        rows += [(a, b, i < wins) for i in range(n)]
        labels += [group] * n
    models = sorted({m for a, b, _ in rows for m in (a, b)})
    return GroupTest(models, sorted(set(labels))).fit(rows, labels)


CYCLE = ("AB", "BC", "CA")


def test_cycle_split_across_groups_cannot_show_group_differences():
    """Different rankings and one shared cycle fit these data equally well."""
    fit = _fit(dict.fromkeys(zip("XYZ", CYCLE, strict=True), (80, 100)))
    result = fit.test_result()
    assert result.win_rates == (0.0, 0, None, None)
    assert result.ranking_fit == (0.0, 0, None, None)
    assert result.group_rankings.df == 1
    assert result.group_rankings.p_value < 1e-20


def test_opposite_cycles_differ_although_rankings_agree():
    cells = {("X", pair): (80, 100) for pair in CYCLE}
    cells |= {("Y", pair): (20, 100) for pair in CYCLE}
    result = _fit(cells).test_result()
    assert result.win_rates.df == 3
    assert result.win_rates.p_value < 1e-20
    assert result.ranking_fit.df == 2
    assert result.ranking_fit.p_value < 1e-20
    assert result.group_rankings.df == 2
    assert result.group_rankings.p_value == pytest.approx(1)


def test_shared_cycle_is_a_ranking_failure_not_a_group_difference():
    result = _fit({(g, pair): (80, 100) for g in "XYZ" for pair in CYCLE}).test_result()
    assert result.win_rates.p_value == pytest.approx(1)
    assert result.ranking_fit.p_value < 1e-20
    assert result.group_rankings.p_value == pytest.approx(1)


def test_win_rate_check_matches_contingency_table():
    result = _fit({("x", "AB"): (58, 100), ("y", "AB"): (42, 100)}).test_result()
    table = stats.chi2_contingency(
        [[58, 42], [42, 58]], correction=False, lambda_="log-likelihood"
    )
    assert result.win_rates.statistic == pytest.approx(table.statistic)
    assert result.win_rates.df == table.dof
    assert result.win_rates.p_value == pytest.approx(table.pvalue)
    assert result.win_rates.min_expected == pytest.approx(50)


def test_min_expected_covers_only_shared_pairs_for_win_rates():
    cells = {("x", "AB"): (6, 10), ("y", "AB"): (4, 10), ("x", "AC"): (1, 2)}
    result = _fit(cells).test_result()
    assert result.win_rates.min_expected == pytest.approx(5)
    assert result.group_rankings.min_expected == pytest.approx(1, abs=1e-3)


def test_pair_order_does_not_change_the_result():
    rows = [("A", "B", i < 30) for i in range(50)]
    rows += [("A", "B", i < 20) for i in range(50)]
    flipped = [
        (b, a, not win) if i % 2 else (a, b, win) for i, (a, b, win) in enumerate(rows)
    ]
    labels = ["x"] * 50 + ["y"] * 50
    fits = [GroupTest(["A", "B"], ["x", "y"]).fit(r, labels) for r in (rows, flipped)]
    assert fits[0].pair_counts() == {("A", "B"): {"x": 50, "y": 50}}
    assert fits[1].pair_counts() == fits[0].pair_counts()
    for one, other in zip(*(fit.test_result() for fit in fits), strict=True):
        assert one.df == other.df
        assert one.statistic == pytest.approx(other.statistic, abs=1e-6)


def test_model_compared_with_itself_is_rejected():
    with pytest.raises(ValueError, match="itself"):
        GroupTest(["A", "B"], ["x"]).fit([("A", "A", True)], ["x"])
