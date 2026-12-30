"""Tests for the Pareto release check."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from winference import compare
from winference.release import _hochberg


def _table(cells):
    """Build rows from {type: (candidate wins, ties, prompts)}."""
    rows = []
    for kind, (wins, ties, n) in cells.items():
        for i in range(n):
            winner = "B" if i < wins else "tie" if i < wins + ties else "A"
            pair = ("A", "B") if i % 2 else ("B", "A")
            rows.append((f"{kind}{i}", kind, *pair, winner))
    return pd.DataFrame(
        rows, columns=["case_id", "type", "version_a", "version_b", "winner"]
    )


SUPPORT = {
    "billing": (240, 0, 400),
    "technical": (177, 0, 340),
    "cancellation": (18, 0, 60),
}
MIX = {"billing": 0.7, "technical": 0.2, "cancellation": 0.1}


def _compare(cells, **options):
    return compare(_table(cells), current="A", candidate="B", by="type", **options)


def test_clear_loss_on_one_type_means_route():
    result = _compare(SUPPORT, mix=MIX)
    assert result.decision == "route"
    assert result.by_type["verdict"].to_dict() == {
        "billing": "better",
        "technical": "no worse",
        "cancellation": "worse",
    }
    expected = 0.7 * 240 / 400 + 0.2 * 177 / 340 + 0.1 * 18 / 60
    assert result.overall["win_rate"] == pytest.approx(expected)
    assert result.overall["low"] < expected < result.overall["high"]
    assert result.regressions is None
    assert "Keep A for cancellation" in str(result)


@pytest.mark.parametrize(
    ("cells", "decision"),
    [
        ({"x": (300, 0, 500), "y": (260, 0, 500)}, "ship"),
        ({"x": (260, 0, 800), "y": (400, 0, 800)}, "route"),
        ({"x": (400, 0, 800), "y": (400, 0, 800)}, "safe"),
        ({"x": (150, 0, 500), "y": (100, 0, 500)}, "don't ship"),
        ({"x": (300, 0, 500), "y": (5, 0, 10)}, "test more"),
        ({"x": (300, 0, 500), "y": (100, 0, 500), "z": (5, 0, 10)}, "test more"),
    ],
)
def test_decision(cells, decision):
    assert _compare(cells).decision == decision


def test_test_more_names_the_unresolved_type():
    text = str(_compare({"billing": (300, 0, 500), "refunds": (5, 0, 10)}))
    assert text.splitlines()[0] == (
        "B vs A: TEST MORE. Not enough evidence for refunds."
    )


def test_interval_matches_scipy_wilson():
    row = _compare({"x": (18, 0, 60)}).by_type.loc["x"]
    wilson = stats.binomtest(18, 60).proportion_ci(method="wilson")
    assert (row["low"], row["high"]) == pytest.approx((wilson.low, wilson.high))


def test_one_type_overall_equals_that_type():
    result = _compare({"x": (18, 0, 60)})
    row = result.by_type.loc["x"]
    assert result.overall.tolist() == pytest.approx(
        row[["win_rate", "low", "high"]].tolist()
    )


def test_ties_count_as_half_a_win():
    result = _compare({"x": (10, 20, 40)})
    assert result.by_type.loc["x", "win_rate"] == pytest.approx(0.5)


def test_repeated_judgments_of_a_prompt_add_no_prompts():
    once = _table(SUPPORT)
    tenfold = pd.concat([once] * 10)
    a, b = (compare(t, current="A", candidate="B", by="type") for t in (once, tenfold))
    pd.testing.assert_frame_equal(a.by_type, b.by_type)


def test_rows_count_separately_without_case_id():
    table = _table({"x": (6, 0, 10)}).drop(columns="case_id")
    result = compare(table, current="A", candidate="B", by="type")
    assert result.by_type.loc["x", "cases"] == 10


def test_default_mix_is_the_share_of_prompts():
    result = _compare({"x": (30, 0, 30), "y": (0, 0, 10)})
    assert result.by_type["share"].to_dict() == {"x": 0.75, "y": 0.25}
    assert result.overall["win_rate"] == pytest.approx(0.75)


def test_mix_is_normalized():
    assert _compare(SUPPORT, mix=dict.fromkeys(SUPPORT, 5)).by_type[
        "share"
    ].tolist() == pytest.approx([1 / 3] * 3)


def test_swapping_the_models_mirrors_the_rates():
    table = _table(SUPPORT)
    b = compare(table, current="A", candidate="B", by="type")
    a = compare(table, current="B", candidate="A", by="type")
    assert a.overall["win_rate"] == pytest.approx(1 - b.overall["win_rate"])
    assert a.overall["low"] == pytest.approx(1 - b.overall["high"])


def test_other_models_are_ignored():
    table = _table(SUPPORT)
    other = table.assign(version_a="C", version_b="B", winner="C")
    result = compare(pd.concat([table, other]), current="A", candidate="B", by="type")
    assert result.by_type["cases"].to_dict() == {
        "billing": 400,
        "technical": 340,
        "cancellation": 60,
    }


@pytest.mark.parametrize(
    ("change", "options", "message"),
    [
        (lambda t: t.drop(columns="winner"), {}, "missing columns"),
        (lambda t: t.assign(winner="b"), {}, "winner"),
        (lambda t: t.assign(winner=None), {}, "missing values"),
        (lambda t: t.assign(case_id=None), {}, "missing values"),
        (lambda t: t.assign(case_id=1), {}, "one type"),
        (lambda t: t, {"candidate": "Z"}, "No comparisons"),
        (lambda t: t, {"candidate": "A"}, "different"),
        (lambda t: t, {"mix": {"billing": 1}}, "mix"),
        (lambda t: t, {"mix": {**MIX, "sales": 1}}, "mix"),
        (lambda t: t, {"mix": {**MIX, "billing": 0}}, "positive"),
        (lambda t: t, {"mix": {**MIX, "billing": float("nan")}}, "positive"),
        (lambda t: t, {"tolerance": 0.5}, "tolerance"),
        (lambda t: t, {"tolerance": -0.1}, "tolerance"),
        (lambda t: t, {"confidence": 95}, "confidence"),
    ],
)
def test_invalid_input(change, options, message):
    arguments = {"current": "A", "candidate": "B", "by": "type"} | options
    with pytest.raises(ValueError, match=message):
        compare(change(_table(SUPPORT)), **arguments)


def _results(cells):
    """Build rows from {type: (both pass, only A, only B, neither)}."""
    rows = []
    for kind, counts in cells.items():
        outcomes = [(1, 1), (1, 0), (0, 1), (0, 0)]
        pairs = [o for o, n in zip(outcomes, counts, strict=True) for _ in range(n)]
        for i, pair in enumerate(pairs):
            for model, passed in zip("AB", pair, strict=True):
                rows.append((f"{kind}{i}", kind, model, bool(passed)))
    return pd.DataFrame(rows, columns=["case_id", "type", "version", "passed"])


PASSED = {"billing": (355, 9, 17, 19), "cancellation": (103, 29, 3, 15)}


def _compare_results(data, **options):
    arguments = {"current": "A", "candidate": "B", "by": "type", "score": "passed"}
    return compare(data, **(arguments | options))


def test_pass_rates_route_and_list_regressions():
    result = _compare_results(_results(PASSED))
    assert result.decision == "route"
    billing = result.by_type.loc["billing"]
    assert billing[["current", "candidate", "change"]].tolist() == pytest.approx(
        [364 / 400, 372 / 400, 8 / 400]
    )
    assert result.by_type["verdict"].tolist() == ["no worse", "worse"]
    assert len(result.regressions) == 9 + 29
    assert result.regressions["type"].value_counts()["cancellation"] == 29
    assert result.regressions.index.name == "case_id"
    assert "38 cases got worse and 20 got better" in str(result)


def test_no_failures_on_few_prompts_is_not_proof():
    few = _compare_results(_results({"x": (20, 0, 0, 0)}))
    many = _compare_results(_results({"x": (200, 0, 0, 0)}))
    assert (few.decision, many.decision) == ("test more", "safe")
    assert few.regressions.empty


def test_change_range_with_only_losses_matches_wilson():
    row = _compare_results(_results({"x": (42, 18, 0, 0)})).by_type.loc["x"]
    loss = stats.binomtest(18, 60).proportion_ci(method="wilson")
    gain = stats.binomtest(0, 60).proportion_ci(method="wilson")
    assert row["low"] == pytest.approx(-loss.high)
    expected = -0.3 + ((0.3 - loss.low) ** 2 + gain.high**2) ** 0.5
    assert row["high"] == pytest.approx(expected)


def test_swapping_models_reverses_the_change():
    data = _results(PASSED)
    b, a = _compare_results(data), _compare_results(data, current="B", candidate="A")
    assert a.overall["change"] == pytest.approx(-b.overall["change"])
    assert a.overall["low"] == pytest.approx(-b.overall["high"])


def test_every_prompt_better():
    result = _compare_results(_results({"x": (0, 0, 50, 0)}))
    assert result.overall["change"] == 1
    assert result.overall["high"] == pytest.approx(1)
    assert result.decision == "ship"


def test_mix_weights_the_overall_change():
    mix = {"billing": 0.9, "cancellation": 0.1}
    result = _compare_results(_results(PASSED), mix=mix)
    assert result.overall["change"] == pytest.approx(0.9 * 0.02 + 0.1 * -26 / 150)


def test_repeated_runs_are_averaged():
    data = _results(PASSED)
    tripled = _compare_results(pd.concat([data] * 3))
    pd.testing.assert_frame_equal(tripled.by_type, _compare_results(data).by_type)


def test_worst_regressions_come_first():
    data = pd.DataFrame(
        {
            "case_id": [1, 1, 2, 2, 3, 3],
            "version": ["A", "B"] * 3,
            "passed": [0.9, 0.7, 1.0, 0.1, 0.5, 0.6],
        }
    )
    result = _compare_results(data, by=None)
    assert result.regressions.index.tolist() == [2, 1]
    assert result.regressions["change"].tolist() == pytest.approx([-0.9, -0.2])


def test_types_are_optional():
    data = _results(PASSED).drop(columns="type")
    assert _compare_results(data, by=None).by_type.index.tolist() == ["all cases"]
    verdicts = compare(_table(SUPPORT), current="A", candidate="B")
    assert verdicts.by_type["cases"].tolist() == [800]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.drop(columns="case_id"), "missing columns: case_id"),
        (lambda t: t.iloc[1:], "1 cases lack a result for both"),
        (lambda t: t.assign(passed="yes"), "True or False"),
        (lambda t: t.assign(passed=5), "from 0 to 1"),
        (lambda t: t.assign(passed=float("nan")), "missing values"),
        (lambda t: t.assign(case_id=1), "one type"),
        (lambda t: t.assign(version="C"), "No results"),
    ],
)
def test_invalid_results(change, message):
    with pytest.raises(ValueError, match=message):
        _compare_results(change(_results(PASSED)))


def test_decision_explains_what_is_already_known():
    cells = {"x": (100, 0, 500), "y": (300, 0, 500), "z": (5, 0, 10)}
    assert str(_compare(cells)).splitlines()[0] == (
        "B vs A: TEST MORE. Not enough evidence for z. Already worse on x."
    )


def _verdicts_at(z_scores):
    """Verdict on "no worse" for types with these z scores."""
    z = np.array(z_scores)
    return _hochberg(lambda level: z > stats.norm.isf(level / 2), 0.05, len(z)).tolist()


def test_hochberg_steps():
    # One-sided levels: 1.96 at .025, 2.24 at .0125, 2.39 at .00833.
    assert _verdicts_at([2.0, 2.0, 2.0]) == [True, True, True]
    assert _verdicts_at([2.0, 2.0, 1.0]) == [False, False, False]
    assert _verdicts_at([2.3, 2.3, 1.0]) == [True, True, False]
    assert _verdicts_at([2.3, 1.0, 1.0]) == [False, False, False]
    assert _verdicts_at([2.5, 1.0, 1.0]) == [True, False, False]


def test_more_types_need_stronger_evidence_of_a_gain():
    gain, flat = (56, 0, 90), (400, 0, 800)
    assert _compare({"x": gain}).decision == "ship"
    many = {"x": gain} | {f"flat{i}": flat for i in range(9)}
    result = _compare(many)
    assert result.by_type.loc["x", "low"] > 0.5
    assert result.by_type.loc["x", "verdict"] == "no worse"
    assert result.decision == "safe"
    assert "checking 10 types" in str(result)
