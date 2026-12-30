"""Pareto release checks: is the new version no worse anywhere and better somewhere?

An overall average can hide a loss on one type of case. ``compare`` runs the
check on each type, using the same cases under both versions. It takes
pass/fail results, scores or head-to-head verdicts.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm

BETTER, NO_WORSE, WORSE, UNCLEAR = "better", "no worse", "worse", "can't tell"


@dataclass(frozen=True)
class Comparison:
    """Result of ``compare``. Print it for a summary.

    ``decision`` is "ship", "safe", "route", "don't ship" or "test more".

    ``by_type`` has one row per type with cases, share, the estimate, its
    low and high, and a verdict. ``overall`` has the estimate for the whole
    mix. The estimate is win_rate for verdicts. For results it is current,
    candidate and change.

    ``regressions`` lists the cases where the candidate scored lower, worst
    first. It is None for verdicts.
    """

    current: str
    candidate: str
    decision: str
    by_type: pd.DataFrame
    overall: pd.Series
    regressions: pd.DataFrame | None
    improved: int | None
    tolerance: float
    confidence: float

    def _types(self, verdict: str) -> str:
        verdicts = self.by_type["verdict"].tolist()
        found = zip(self.by_type.index, verdicts, strict=True)
        return ", ".join(str(kind) for kind, value in found if value == verdict)

    def __str__(self) -> str:
        """Return the decision, its reason and the evidence for each type."""
        better, worse = self._types(BETTER), self._types(WORSE)
        gain = f" Better on {better}." if better else ""
        loss = f" Already worse on {worse}." if worse else ""
        reason = {
            "ship": f"No type is worse.{gain}",
            "safe": "No type is worse, but none is clearly better.",
            "route": f"Keep {self.current} for {worse}.{gain}",
            "don't ship": f"Worse on {worse}.",
            "test more": f"Not enough evidence for {self._types(UNCLEAR)}.{loss}",
        }[self.decision]
        rows, total = self.by_type, self.overall
        table = pd.DataFrame({"cases": rows["cases"]})
        spans = list(zip(rows["low"], rows["high"], strict=True))
        if self.regressions is None:
            table[f"{self.candidate} wins"] = rows["win_rate"].map("{:.0%}".format)
            ranges = [f"{low:.0%}-{high:.0%}" for low, high in spans]
            notes = [
                f"On your mix, {self.candidate} wins {total['win_rate']:.0%} "
                f"({total['low']:.0%}-{total['high']:.0%}). "
                "Ties count as half a win.",
                f"No worse means a win rate above {0.5 - self.tolerance:.0%}.",
            ]
        else:
            table[self.current] = rows["current"].map("{:.0%}".format)
            table[self.candidate] = rows["candidate"].map("{:.0%}".format)
            table["change"] = rows["change"].map(_points)
            ranges = [f"{_points(low)} to {_points(high)}" for low, high in spans]
            notes = [
                f"On your mix, the change is {_points(total['change'])} points "
                f"({_points(total['low'])} to {_points(total['high'])}).",
                f"{len(self.regressions)} cases got worse and {self.improved} "
                "got better. See result.regressions.",
                f"No worse means a drop of less than {100 * self.tolerance:g} points.",
            ]
        if len(rows) > 1:
            notes.append(
                f"Better and no worse allow for checking {len(rows)} types. "
                "Ranges do not."
            )
        table[f"{self.confidence:.0%} range"] = ranges
        table["verdict"] = rows["verdict"]
        return "\n".join(
            [
                f"{self.candidate} vs {self.current}: {self.decision.upper()}. "
                f"{reason}\n",
                f"{table.rename_axis(None).to_string()}\n",
                *notes,
            ]
        )


def _points(change: Any) -> str:
    return f"{round(100 * change):+d}"


def _wilson(
    rate: NDArray[np.float64], n: NDArray[np.int_], confidence: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Wilson interval for a mean of scores between 0 and 1.

    SciPy's version needs whole numbers of wins, and ties give halves. Such
    scores vary no more than wins and losses with the same mean, so the
    interval is conservative when there are ties or repeated judgments.
    """
    z2 = norm.ppf((1 + confidence) / 2) ** 2
    center = (rate + z2 / (2 * n)) / (1 + z2 / n)
    half = np.sqrt(z2 * (rate * (1 - rate) / n + z2 / (4 * n**2))) / (1 + z2 / n)
    return center - half, center + half


def _change_interval(
    gain: NDArray[np.float64],
    loss: NDArray[np.float64],
    n: NDArray[np.int_],
    confidence: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Interval for the mean change, from mean gain and mean loss per case.

    Combines the two Wilson intervals (Zou and Donner 2008), allowing for the
    correlation of gains and losses, since a case cannot do both. The usual
    paired t interval has zero width when no case changes, which would call
    a handful of unchanged cases proof.
    """
    gain_low, gain_high = _wilson(gain, n, confidence)
    loss_low, loss_high = _wilson(loss, n, confidence)
    room = (1 - gain) * (1 - loss)
    correlation = -np.sqrt(
        np.divide(gain * loss, room, out=np.zeros_like(room), where=room > 0)
    )

    def width(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.sqrt(a**2 + b**2 - 2 * correlation * a * b)

    change = gain - loss
    return (
        change - width(gain - gain_low, loss_high - loss),
        change + width(gain_high - gain, loss - loss_low),
    )


def _select(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        msg = f"data is missing columns: {', '.join(missing)}"
        raise ValueError(msg)
    return data.loc[:, columns]


def _type_of_case(rows: pd.DataFrame, by: str | None, case: Any) -> pd.Series:
    kind = np.full(len(rows), "all cases") if by is None else rows[by].to_numpy()
    kinds = pd.Series(kind).groupby(np.asarray(case), sort=False)
    if np.any(kinds.nunique() > 1):
        msg = "Each case_id must have one type"
        raise ValueError(msg)
    return kinds.first()


def _from_verdicts(
    data: pd.DataFrame, current: str, candidate: str, by: str | None
) -> pd.DataFrame:
    """Return the candidate's win rate on each case, with its type."""
    has_case = "case_id" in data.columns
    columns = ["version_a", "version_b", "winner", *([] if by is None else [by])]
    rows = _select(data, columns + ["case_id"] * has_case)
    versions = [current, candidate]
    rows = rows.loc[
        rows["version_a"].isin(versions)
        & rows["version_b"].isin(versions)
        & (rows["version_a"] != rows["version_b"])
    ]
    if rows.empty:
        msg = f"No comparisons between {current} and {candidate}"
        raise ValueError(msg)
    if rows.isna().to_numpy().any():
        msg = "Comparisons have missing values"
        raise ValueError(msg)
    score = rows["winner"].map({candidate: 1.0, "tie": 0.5, current: 0.0})
    if score.isna().any():
        msg = f"winner must be {current!r}, {candidate!r} or 'tie'"
        raise ValueError(msg)

    case = rows["case_id"].to_numpy() if has_case else np.arange(len(rows))
    win_rate = pd.Series(score.to_numpy()).groupby(case, sort=False).mean()
    return pd.DataFrame({"type": _type_of_case(rows, by, case), "win_rate": win_rate})


def _from_results(
    data: pd.DataFrame, current: str, candidate: str, by: str | None, score: str
) -> pd.DataFrame:
    """Return both models' mean score on each case, with its type."""
    rows = _select(data, ["case_id", "version", score, *([] if by is None else [by])])
    rows = rows.loc[rows["version"].isin([current, candidate])]
    if rows.empty:
        msg = f"No results for {current} or {candidate}"
        raise ValueError(msg)
    if rows.isna().to_numpy().any():
        msg = "Results have missing values"
        raise ValueError(msg)
    if not pd.api.types.is_numeric_dtype(rows[score]):
        msg = f"{score} must be True or False, or a number from 0 to 1"
        raise ValueError(msg)
    values = rows[score].astype(float)
    if not values.between(0, 1).all():
        msg = f"{score} must be from 0 to 1. Rescale it first"
        raise ValueError(msg)

    means = (
        values.groupby([rows["case_id"], rows["version"]], sort=False)
        .mean()
        .unstack()
        .reindex(columns=[current, candidate])
    )
    unpaired = int(means.isna().any(axis=1).sum())
    if unpaired:
        msg = (
            f"{unpaired} cases lack a result for both {current} and {candidate}. "
            "Drop them, or score a failed run as 0"
        )
        raise ValueError(msg)
    return pd.DataFrame(
        {
            "type": _type_of_case(rows, by, rows["case_id"]),
            "current": means[current],
            "candidate": means[candidate],
            "change": means[candidate] - means[current],
        }
    )


def _shares(
    mix: Mapping[Any, float] | None, types: Any, cases: NDArray[np.int_]
) -> NDArray[np.float64]:
    if mix is None:
        return cases / cases.sum()
    if set(mix) != set(types):
        msg = f"mix must give a share for exactly these types: {list(types)}"
        raise ValueError(msg)
    share = np.array([float(mix[kind]) for kind in types])
    if not np.all(np.isfinite(share) & (share > 0)):
        msg = "mix shares must be positive and finite"
        raise ValueError(msg)
    return share / share.sum()


def _hochberg(
    passes: Callable[[float], NDArray[np.bool_]], alpha: float, n_types: int
) -> NDArray[np.bool_]:
    """Types that pass after allowing for the number of types (Hochberg 1988).

    ``passes(level)`` tells which types pass a test at that level. If all types
    pass at ``alpha``, no correction is needed. If all but one do at half of
    ``alpha``, those stand, and so on. This keeps the chance of any false pass
    at ``alpha`` when types are independent, as they are when each case has
    one type.
    """
    for allowed_misses in range(n_types):
        passed = passes(alpha / (allowed_misses + 1))
        if passed.sum() >= n_types - allowed_misses:
            return passed
    return np.zeros(n_types, dtype=bool)


def _verdicts(
    interval: Callable[[float], tuple[NDArray[np.float64], NDArray[np.float64]]],
    even: float,
    tolerance: float,
    confidence: float,
    n_types: int,
) -> list[str]:
    alpha, floor = 1 - confidence, even - tolerance
    better = _hochberg(lambda a: interval(1 - a)[0] > even, alpha, n_types)
    no_worse = _hochberg(lambda a: interval(1 - a)[0] > floor, alpha, n_types)
    # Uncorrected: a false "worse" only keeps the version already in use.
    worse = interval(confidence)[1] < floor
    return np.select(
        [better, no_worse, worse], [BETTER, NO_WORSE, WORSE], UNCLEAR
    ).tolist()


def _decide(verdicts: list[str]) -> str:
    found = set(verdicts)
    if UNCLEAR in found:
        return "test more"
    if WORSE in found:
        return "don't ship" if found == {WORSE} else "route"
    return "ship" if BETTER in found else "safe"


def compare(
    data: pd.DataFrame,
    *,
    current: str,
    candidate: str,
    by: str | None = None,
    score: str | None = None,
    mix: Mapping[Any, float] | None = None,
    tolerance: float = 0.05,
    confidence: float = 0.95,
) -> Comparison:
    """Check whether ``candidate`` can replace ``current`` without a loss anywhere.

    Both versions must have run on the same cases. This is a check before
    release, not an analysis of a live test where each user sees one version.
    Pass either:

    - Results: one row per case and version, with columns case_id, version and
      the ``score`` column. Scores are True or False, or numbers from 0 to 1.
      The estimate is the change in the mean score.
    - Verdicts: one row per judgment, with columns version_a, version_b and
      winner. The winner is a version name or "tie", which counts as half a
      win. Leave ``score`` unset. The estimate is the candidate's win rate,
      compared with an even split. Without a case_id column, every row counts
      as a separate case.

    Repeated runs or judgments of a case are averaged, so each case counts
    once. Rows for other versions are ignored.

    Each type gets a verdict: "better" than ``current``, "no worse" (any drop is
    smaller than ``tolerance``), "worse" (the drop is larger), or "can't tell".
    The decision is

    - "ship" if no type is worse and at least one is better,
    - "safe" if no type is worse and none is clearly better,
    - "route" if some types are worse and the rest are not,
    - "don't ship" if every type is worse,
    - "test more" if any type is unclear.

    "Better" and "no worse" allow for the number of types (Hochberg 1988). The
    chance of any false "better" is about ``(1 - confidence) / 2`` at most, and
    likewise for any false "no worse". "Worse" is not adjusted, since a mistake
    there only keeps the version already in use. None of this covers checking
    again as data arrive, or picking the best of many candidates.

    Args:
        data: Results or verdicts, as above.
        current: The version in use.
        candidate: The version that may replace it.
        by: Column holding the type of case. Without it, all cases form
            one type.
        score: Column holding each version's result. Leave unset for verdicts.
        mix: Share of real use for each type, rescaled to sum to 1. Defaults
            to the share of cases in the data. It affects only the overall
            estimate, not the decision.
        tolerance: How large a drop still counts as no worse. 0.05 is 5
            percentage points.
        confidence: Coverage of each range.

    Returns:
        The decision with the evidence for each type.

    Raises:
        ValueError: If the data, mix, tolerance or confidence is invalid.
    """
    if current == candidate:
        msg = "current and candidate must be different versions"
        raise ValueError(msg)
    if not 0 <= tolerance < 0.5:
        msg = "tolerance must be at least 0 and below 0.5"
        raise ValueError(msg)
    if not 0 < confidence < 1:
        msg = "confidence must be between 0 and 1"
        raise ValueError(msg)

    if score is None:
        per_case = _from_verdicts(data, current, candidate, by)
        measures, even = ["win_rate"], 0.5
    else:
        per_case = _from_results(data, current, candidate, by, score)
        measures, even = ["current", "candidate", "change"], 0.0

    code, types = pd.factorize(per_case["type"])
    cases = np.bincount(code)
    share = _shares(mix, types, cases)

    def mean(values: Any) -> NDArray[np.float64]:
        return np.bincount(code, np.asarray(values, dtype=float)) / cases

    means = {name: mean(per_case[name]) for name in measures}
    estimate = means[measures[-1]]

    regressions, improved = None, None
    if score is None:

        def interval(
            level: float,
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            return _wilson(estimate, cases, level)

    else:
        change = np.asarray(per_case["change"], dtype=float)
        gain, loss = mean(np.maximum(change, 0)), mean(np.maximum(-change, 0))

        def interval(
            level: float,
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            return _change_interval(gain, loss, cases, level)

        regressions = (
            per_case.loc[change < 0]
            .sort_values("change", kind="stable")
            .rename(columns={"type": by or "type"})
            .rename_axis("case_id")
        )
        improved = int(np.sum(change > 0))

    low, high = interval(confidence)
    verdict = _verdicts(interval, even, tolerance, confidence, len(types))

    # Combine the ranges by type by the method of variance estimates recovery
    # (Zou and Donner 2008), which keeps their asymmetry.
    overall = {name: float(share @ value) for name, value in means.items()}
    total = overall[measures[-1]]
    overall["low"] = total - float(np.linalg.norm(share * (estimate - low)))
    overall["high"] = total + float(np.linalg.norm(share * (high - estimate)))

    return Comparison(
        current=current,
        candidate=candidate,
        decision=_decide(verdict),
        by_type=pd.DataFrame(
            {
                "cases": cases,
                "share": share,
                **means,
                "low": low,
                "high": high,
                "verdict": verdict,
            },
            index=pd.Index(types, name=by or "type"),
        ),
        overall=pd.Series(overall),
        regressions=regressions,
        improved=improved,
        tolerance=tolerance,
        confidence=confidence,
    )
