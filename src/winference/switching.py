"""Can I switch models without making any part of my work worse?

An overall win rate can hide a loss on one type of prompt. ``compare`` checks
each type separately and recommends switching, staying, routing by type, or
testing more.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.stats import norm

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

NO_WORSE, WORSE, UNCLEAR = "no worse", "worse", "can't tell"


@dataclass(frozen=True)
class Comparison:
    """Result of ``compare``. Print it for a summary.

    ``decision`` is "switch", "stay", "route" or "test more". ``by_type`` has
    one row per type with prompts, share, win_rate, low, high and verdict.
    ``win_rate``, ``low`` and ``high`` describe the candidate on the whole mix.
    """

    current: str
    candidate: str
    decision: str
    by_type: pd.DataFrame
    win_rate: float
    low: float
    high: float
    tolerance: float
    confidence: float

    def __str__(self) -> str:
        """Return the decision, its reason and the evidence for each type."""

        def types(verdict: str) -> str:
            verdicts = self.by_type["verdict"].tolist()
            found = zip(self.by_type.index, verdicts, strict=True)
            return ", ".join(str(kind) for kind, value in found if value == verdict)

        reason = {
            "switch": f"{self.candidate} is no worse on every type.",
            "stay": f"{self.candidate} is worse on every type.",
            "route": f"Keep {self.current} for {types(WORSE)}.",
            "test more": f"Not enough evidence for {types(UNCLEAR)}.",
        }[self.decision]
        table = pd.DataFrame(
            {
                "prompts": self.by_type["prompts"],
                f"{self.candidate} wins": self.by_type["win_rate"].map("{:.0%}".format),
                f"{self.confidence:.0%} range": [
                    f"{low:.0%}-{high:.0%}"
                    for low, high in zip(
                        self.by_type["low"], self.by_type["high"], strict=True
                    )
                ],
                "verdict": self.by_type["verdict"],
            }
        ).rename_axis(None)
        return (
            f"{self.candidate} vs {self.current}: {self.decision.upper()}. {reason}\n\n"
            f"{table.to_string()}\n\n"
            f"On your mix, {self.candidate} wins {self.win_rate:.0%} "
            f"({self.low:.0%}-{self.high:.0%}). Ties count as half a win.\n"
            f"No worse means a win rate above {0.5 - self.tolerance:.0%}."
        )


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


def _candidate_scores(
    data: pd.DataFrame, current: str, candidate: str, by: str
) -> pd.DataFrame:
    """Return one candidate score per prompt, with its type."""
    has_prompt = "prompt_id" in data.columns
    columns = [by, "model_a", "model_b", "winner"] + ["prompt_id"] * has_prompt
    missing = [column for column in columns if column not in data.columns]
    if missing:
        msg = f"data is missing columns: {', '.join(missing)}"
        raise ValueError(msg)

    models = [current, candidate]
    rows = data.loc[
        data["model_a"].isin(models)
        & data["model_b"].isin(models)
        & (data["model_a"] != data["model_b"]),
        columns,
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

    prompt = rows["prompt_id"].to_numpy() if has_prompt else np.arange(len(rows))
    scores = pd.DataFrame(
        {"type": rows[by].to_numpy(), "prompt": prompt, "score": score.to_numpy()}
    ).groupby("prompt", sort=False)
    if np.any(scores["type"].nunique() > 1):
        msg = "Each prompt_id must have one type"
        raise ValueError(msg)
    return scores.agg(type=("type", "first"), score=("score", "mean"))


def compare(
    data: pd.DataFrame,
    *,
    current: str,
    candidate: str,
    by: str,
    mix: Mapping[Any, float] | None = None,
    tolerance: float = 0.05,
    confidence: float = 0.95,
) -> Comparison:
    """Decide whether ``candidate`` can replace ``current`` on every type of prompt.

    The candidate is "no worse" on a type when the whole range for its win
    rate lies above ``0.5 - tolerance``, and "worse" when it lies below.
    Otherwise the data can't tell. The decision is "switch" if every type is no
    worse, "stay" if every type is worse, "route" if some are each, and "test
    more" if any type is unclear.

    A win rate says which answer judges preferred, not whether either answer
    was acceptable. Check for harmful answers separately. With many types,
    some will look worse by chance.

    Args:
        data: One row per judgment, with columns model_a, model_b, winner and
            the ``by`` column. The winner is a model name or "tie", which
            counts as half a win. An optional prompt_id column averages
            repeated judgments so each prompt counts once. Without it, every
            row counts as a separate prompt. Rows for other models are ignored.
        current: The model in use.
        candidate: The model that may replace it.
        by: Column holding the type of prompt.
        mix: Share of real use for each type, rescaled to sum to 1. Defaults
            to the share of prompts in the data. It affects only the overall
            win rate, not the decision.
        tolerance: How far below 50% the candidate's win rate may fall and
            still count as no worse.
        confidence: Coverage of each range.

    Returns:
        The decision with the evidence for each type.

    Raises:
        ValueError: If the data, mix, tolerance or confidence is invalid.
    """
    if current == candidate:
        msg = "current and candidate must be different models"
        raise ValueError(msg)
    if not 0 <= tolerance < 0.5:
        msg = "tolerance must be at least 0 and below 0.5"
        raise ValueError(msg)
    if not 0 < confidence < 1:
        msg = "confidence must be between 0 and 1"
        raise ValueError(msg)

    scores = _candidate_scores(data, current, candidate, by)
    groups = scores.groupby("type", sort=False)["score"]
    types = groups.size().index
    prompts = np.asarray(groups.size(), dtype=int)
    rate = np.asarray(groups.mean(), dtype=float)

    if mix is None:
        share = prompts.astype(float)
    elif set(mix) != set(types):
        msg = f"mix must give a share for exactly these types: {list(types)}"
        raise ValueError(msg)
    else:
        share = np.array([float(mix[kind]) for kind in types])
        if not np.all(np.isfinite(share) & (share > 0)):
            msg = "mix shares must be positive and finite"
            raise ValueError(msg)
    share /= share.sum()

    low, high = _wilson(rate, prompts, confidence)
    floor = 0.5 - tolerance
    verdict = np.select([low > floor, high < floor], [NO_WORSE, WORSE], UNCLEAR)
    found = set(verdict.tolist())
    if UNCLEAR in found:
        decision = "test more"
    elif found == {NO_WORSE}:
        decision = "switch"
    elif found == {WORSE}:
        decision = "stay"
    else:
        decision = "route"

    # Combine the per-type Wilson ranges by the method of variance estimates
    # recovery (Zou and Donner 2008), which keeps their asymmetry.
    overall = float(share @ rate)
    return Comparison(
        current=current,
        candidate=candidate,
        decision=decision,
        by_type=pd.DataFrame(
            {
                "prompts": prompts,
                "share": share,
                "win_rate": rate,
                "low": low,
                "high": high,
                "verdict": verdict,
            },
            index=types.rename(by),
        ),
        win_rate=overall,
        low=overall - float(np.linalg.norm(share * (rate - low))),
        high=overall + float(np.linalg.norm(share * (high - rate))),
        tolerance=tolerance,
        confidence=confidence,
    )
