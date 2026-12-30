"""Tests for the model-switching comparison."""

import pandas as pd
import pytest
from scipy import stats

from winference import compare


def _table(cells):
    """Build rows from {type: (candidate wins, ties, prompts)}."""
    rows = []
    for kind, (wins, ties, n) in cells.items():
        for i in range(n):
            winner = "B" if i < wins else "tie" if i < wins + ties else "A"
            pair = ("A", "B") if i % 2 else ("B", "A")
            rows.append((f"{kind}{i}", kind, *pair, winner))
    return pd.DataFrame(
        rows, columns=["prompt_id", "type", "model_a", "model_b", "winner"]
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
        "billing": "no worse",
        "technical": "no worse",
        "cancellation": "worse",
    }
    expected = 0.7 * 240 / 400 + 0.2 * 177 / 340 + 0.1 * 18 / 60
    assert result.win_rate == pytest.approx(expected)
    assert result.low < expected < result.high
    assert "Keep A for cancellation" in str(result)


@pytest.mark.parametrize(
    ("cells", "decision"),
    [
        ({"x": (300, 0, 500), "y": (260, 0, 500)}, "switch"),
        ({"x": (150, 0, 500), "y": (100, 0, 500)}, "stay"),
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
    assert (result.win_rate, result.low, result.high) == pytest.approx(
        (row["win_rate"], row["low"], row["high"])
    )


def test_ties_count_as_half_a_win():
    result = _compare({"x": (10, 20, 40)})
    assert result.by_type.loc["x", "win_rate"] == pytest.approx(0.5)


def test_repeated_judgments_of_a_prompt_add_no_prompts():
    once = _table(SUPPORT)
    tenfold = pd.concat([once] * 10)
    a, b = (compare(t, current="A", candidate="B", by="type") for t in (once, tenfold))
    pd.testing.assert_frame_equal(a.by_type, b.by_type)


def test_rows_count_separately_without_prompt_id():
    table = _table({"x": (6, 0, 10)}).drop(columns="prompt_id")
    result = compare(table, current="A", candidate="B", by="type")
    assert result.by_type.loc["x", "prompts"] == 10


def test_default_mix_is_the_share_of_prompts():
    result = _compare({"x": (30, 0, 30), "y": (0, 0, 10)})
    assert result.by_type["share"].to_dict() == {"x": 0.75, "y": 0.25}
    assert result.win_rate == pytest.approx(0.75)


def test_mix_is_normalized():
    assert _compare(SUPPORT, mix=dict.fromkeys(SUPPORT, 5)).by_type[
        "share"
    ].tolist() == pytest.approx([1 / 3] * 3)


def test_swapping_the_models_mirrors_the_rates():
    table = _table(SUPPORT)
    b = compare(table, current="A", candidate="B", by="type")
    a = compare(table, current="B", candidate="A", by="type")
    assert a.win_rate == pytest.approx(1 - b.win_rate)
    assert a.low == pytest.approx(1 - b.high)


def test_other_models_are_ignored():
    table = _table(SUPPORT)
    other = table.assign(model_a="C", model_b="B", winner="C")
    result = compare(pd.concat([table, other]), current="A", candidate="B", by="type")
    assert result.by_type["prompts"].to_dict() == {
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
        (lambda t: t.assign(prompt_id=None), {}, "missing values"),
        (lambda t: t.assign(prompt_id=1), {}, "one type"),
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
