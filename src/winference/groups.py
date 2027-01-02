"""Heterogeneous group testing and per-group calibration.

Tests whether model strengths are constant across prompt categories
(homogeneous BT) or differ by category (heterogeneous BT).  If
heterogeneity is warranted, fits per-category BT models and provides
composable win rate predictions for any target distribution over categories.

"Do groups differ?" and "does one ranking fit?" are separate questions, so
four models are compared. Each comparison cell is one pair in one group::

                      Bradley-Terry ranking   unrestricted win rates
    shared by groups          M0                       M2
    free by group             M1                       M3

    win_rates       M2 vs M3   Do shared pairs have different win rates?
    ranking_fit     M1 vs M3   Does a ranking fit within each group?
    group_rankings  M0 vs M1   Do rankings differ, assuming rankings hold?

The total misfit M0 vs M3 splits through M1 or through M2. A cycle spread
over groups that share no pairs is all "group difference" on the first path
and all "ranking failure" on the second. Only shared pairs can tell them apart.
"""

from collections import Counter
from typing import TYPE_CHECKING, NamedTuple, Self

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import DisjointSet
from scipy.special import xlogy

from winference.bradley_terry import BradleyTerry

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import NDArray


class LikelihoodRatio(NamedTuple):
    """One likelihood-ratio check.

    ``p_value`` is None when ``df`` is 0, because the data cannot answer the
    question. ``min_expected`` is the smallest number of wins or losses the
    null model expects in any cell the check uses.
    """

    statistic: float
    df: int
    p_value: float | None
    min_expected: float | None


class GroupTestResult(NamedTuple):
    """The three checks returned by ``GroupTest.test_result``."""

    win_rates: LikelihoodRatio
    ranking_fit: LikelihoodRatio
    group_rankings: LikelihoodRatio


def _likelihood_ratio(
    wins: NDArray[np.float64],
    n: NDArray[np.float64],
    null: NDArray[np.float64],
    alternative: NDArray[np.float64],
    df: int,
    used: NDArray[np.bool_],
) -> LikelihoodRatio:
    if df == 0:
        return LikelihoodRatio(0.0, 0, None, None)
    ll_null, ll_alt = (
        float(np.sum(xlogy(wins, p) + xlogy(n - wins, 1 - p)))
        for p in (null, alternative)
    )
    if not np.isfinite(ll_null) or not np.isfinite(ll_alt):
        msg = "Nonfinite group likelihood"
        raise RuntimeError(msg)
    statistic = max(0.0, 2 * (ll_alt - ll_null))
    return LikelihoodRatio(
        statistic=statistic,
        df=df,
        p_value=float(stats.chi2.sf(statistic, df)),
        min_expected=float(np.min((n * np.minimum(null, 1 - null))[used])),
    )


class GroupTest:
    """Likelihood-ratio tests for differences across prompt groups.

    Examples:
        >>> from winference import GroupTest
        >>> comparisons = [("A", "B", True)] * 20 + [("A", "B", False)] * 20
        >>> group_labels = ["math"] * 20 + ["creative"] * 20
        >>> gt = GroupTest(models=["A", "B"], groups=["math", "creative"])
        >>> _ = gt.fit(comparisons, group_labels)
        >>> gt.test_result().win_rates.p_value < 0.05  # A wins math, B creative
        True
    """

    def __init__(self, models: list[str], groups: list[str]) -> None:
        """Create an unfitted test over ``models`` and ``groups``.

        Args:
            models: Model names, in the order used for indexing.
            groups: Group/category labels a comparison can belong to.

        Raises:
            ValueError: For duplicate model or group names.
        """
        if len(set(models)) != len(models) or len(set(groups)) != len(groups):
            msg = "Model and group names must be unique within each list"
            raise ValueError(msg)
        self.models = list(models)
        self.groups = list(groups)
        self.n_models = len(models)
        self.n_groups = len(groups)
        self.bt_null: BradleyTerry | None = None
        self.bt_per_group: dict[str, BradleyTerry] = {}
        self._group_labels: list[str] = []
        self._cells: dict[tuple[str, tuple[str, str]], tuple[int, int]] = {}

    @property
    def group_labels(self) -> list[str]:
        """Group label of each fitted comparison, in the order supplied."""
        return list(self._group_labels)

    def fit(
        self,
        comparisons: list[tuple[str, str, bool]],
        group_labels: list[str],
        reg: float = 1e-4,
    ) -> Self:
        """Fit null (pooled) and alternative (per-group) BT models.

        Args:
            comparisons: List of (model_a, model_b, a_wins) tuples.
            group_labels: Category label for each comparison, same length as
                comparisons.
            reg: Regularization for BT fitting.

        Returns:
            Self for method chaining.

        Raises:
            ValueError: For empty, unpaired or undeclared group data, a model
                compared with itself, or a negative or nonfinite
                regularization strength.
        """
        if len(comparisons) != len(group_labels):
            msg = "comparisons and group_labels must have same length"
            raise ValueError(msg)

        if not np.isfinite(reg) or reg < 0:
            msg = "Regularization must be finite and nonnegative"
            raise ValueError(msg)
        if not comparisons:
            msg = "At least one comparison is required"
            raise ValueError(msg)
        if set(group_labels).difference(self.groups):
            msg = "Comparison has an unknown group label"
            raise ValueError(msg)
        if any(a == b for a, b, _ in comparisons):
            msg = "A model cannot be compared with itself"
            raise ValueError(msg)

        self.bt_null = BradleyTerry(self.models)
        self.bt_null.fit(comparisons, reg=reg)

        self.bt_per_group = {}
        for g in self.groups:
            g_comps = [
                c for c, gl in zip(comparisons, group_labels, strict=True) if gl == g
            ]
            if not g_comps:
                continue
            bt_g = BradleyTerry(self.models)
            bt_g.fit(g_comps, reg=reg)
            self.bt_per_group[g] = bt_g

        self._group_labels = list(group_labels)
        order = {model: i for i, model in enumerate(self.models)}
        self._cells = {}
        for (a, b, a_wins), group in zip(comparisons, group_labels, strict=True):
            forward = order[a] < order[b]
            cell = (group, (a, b) if forward else (b, a))
            wins, n = self._cells.get(cell, (0, 0))
            self._cells[cell] = (wins + (bool(a_wins) == forward), n + 1)
        return self

    def pair_counts(self) -> dict[tuple[str, str], dict[str, int]]:
        """Return {(model_a, model_b): {group: comparisons}} for observed pairs.

        Pairs listed under a single group say nothing directly about whether
        groups differ.
        """
        counts: dict[tuple[str, str], dict[str, int]] = {}
        for (group, pair), (_, n) in self._cells.items():
            counts.setdefault(pair, {})[group] = n
        return counts

    def _rank(self, pairs: Iterable[tuple[str, str]]) -> int:
        """Each connected set of models has one arbitrary strength offset."""
        components = DisjointSet(self.models)
        for a, b in pairs:
            components.merge(a, b)
        return self.n_models - components.n_subsets

    def test_result(self) -> GroupTestResult:
        """Test win rates, ranking fit and rankings across groups.

        How to read the three checks:

        - ``win_rates`` rejects: groups differ on pairs they share. This does
          not assume a ranking.
        - ``ranking_fit`` rejects: some group has cycles or other departures
          from Bradley-Terry. Do not rely on ``group_rankings`` or on
          per-group strengths.
        - Only ``group_rankings`` rejects: either groups differ or no common
          ranking exists. A passing or untestable ``ranking_fit`` does not
          settle which. Collect pairs in more than one group.

        The p-values use a chi-square approximation. It is unreliable for
        sparse cells (``min_expected`` below about 5), and large ``reg``
        values inflate ``ranking_fit``.

        Returns:
            The three likelihood-ratio checks. A check with no degrees of
            freedom is untestable and has a ``p_value`` of None.

        Raises:
            RuntimeError: If fit() has not been called or a likelihood
                is nonfinite.
        """
        if self.bt_null is None:
            msg = "Call .fit() first"
            raise RuntimeError(msg)

        groups = [group for group, _ in self._cells]
        pairs = [pair for _, pair in self._cells]
        wins, n = np.array(list(self._cells.values()), dtype=float).T

        index = {pair: i for i, pair in enumerate(dict.fromkeys(pairs))}
        pair_id = np.array([index[pair] for pair in pairs])
        pooled = np.bincount(pair_id, wins) / np.bincount(pair_id, n)
        shared = np.bincount(pair_id)[pair_id] > 1

        one_ranking = np.array([self.bt_null.win_probability(*p) for p in pairs])
        own_ranking = np.array(
            [
                self.bt_per_group[g].win_probability(*p)
                for g, p in zip(groups, pairs, strict=True)
            ]
        )
        one_rate, own_rate = pooled[pair_id], wins / n

        rank_one = self._rank(pairs)
        rank_own = sum(
            self._rank(p for g, p in self._cells if g == group)
            for group in self.bt_per_group
        )
        every = np.ones(len(pairs), dtype=bool)
        return GroupTestResult(
            win_rates=_likelihood_ratio(
                wins, n, one_rate, own_rate, len(pairs) - len(index), shared
            ),
            ranking_fit=_likelihood_ratio(
                wins, n, own_ranking, own_rate, len(pairs) - rank_own, every
            ),
            group_rankings=_likelihood_ratio(
                wins, n, one_ranking, own_ranking, rank_own - rank_one, every
            ),
        )

    def per_group_strengths(self) -> dict[str, dict[str, float]]:
        """Return {group: {model: theta}} for each fitted group."""
        return {g: bt.strengths() for g, bt in self.bt_per_group.items()}


class GroupCalibrator:
    """Composable win rate calibration using per-group BT models.

    After fitting per-group BT models, compute win rates for *any*
    target distribution over groups:

        P(i > j | pi*) = sum_k  pi*_k * sigmoid(theta_{i,k} - theta_{j,k})

    This is the key advantage: calibration that transfers under
    distribution shift.
    """

    def __init__(self, group_test: GroupTest) -> None:
        """Wrap a fitted GroupTest.

        Args:
            group_test: A fitted GroupTest object.

        Raises:
            RuntimeError: If the GroupTest has not been fitted.
        """
        if group_test.bt_null is None:
            msg = "GroupTest must be fitted"
            raise RuntimeError(msg)
        self.gt = group_test

    def win_probability(
        self,
        model_a: str,
        model_b: str,
        target_distribution: dict[str, float] | None = None,
    ) -> float:
        """Composite win probability under a target group distribution.

        Args:
            model_a: First model name.
            model_b: Second model name.
            target_distribution: Dict mapping group to weight. Weights are
                normalized internally. If None, uses the empirical distribution
                from the training data.

        Returns:
            Composite win probability P(model_a beats model_b).
        """
        if target_distribution is None:
            target_distribution = self._empirical_distribution()

        total = sum(target_distribution.values())
        pi = {g: w / total for g, w in target_distribution.items()}

        p = 0.0
        for g, weight in pi.items():
            if g in self.gt.bt_per_group:
                p += weight * self.gt.bt_per_group[g].win_probability(model_a, model_b)
            elif self.gt.bt_null is not None:
                p += weight * self.gt.bt_null.win_probability(model_a, model_b)
        return p

    def win_probability_matrix(
        self,
        target_distribution: dict[str, float] | None = None,
    ) -> NDArray[np.float64]:
        """NxN composite win probability matrix."""
        models = self.gt.models
        n = len(models)
        W = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    W[i, j] = self.win_probability(
                        models[i], models[j], target_distribution
                    )
                else:
                    W[i, j] = 0.5
        return W

    def _empirical_distribution(self) -> dict[str, float]:
        """Group weights proportional to number of comparisons."""
        counts = Counter(self.gt.group_labels)
        return dict(counts)

    def sensitivity_analysis(
        self,
        model_a: str,
        model_b: str,
        n_draws: int = 1000,
        concentration: float = 1.0,
    ) -> dict[str, float]:
        """How much does P(a > b) vary as the target distribution changes?

        Draws random target distributions from Dirichlet(concentration)
        and reports the range and std of the composite win probability.
        """
        groups = list(self.gt.bt_per_group.keys())
        K = len(groups)
        if K < 2:
            p = self.win_probability(model_a, model_b)
            return {"mean": p, "std": 0.0, "min": p, "max": p}

        alpha = np.full(K, concentration)
        draws = np.random.dirichlet(alpha, size=n_draws)

        probs = []
        for draw in draws:
            pi = dict(zip(groups, draw, strict=True))
            probs.append(self.win_probability(model_a, model_b, pi))
        probs_arr = np.array(probs)

        return {
            "mean": float(probs_arr.mean()),
            "std": float(probs_arr.std()),
            "min": float(probs_arr.min()),
            "max": float(probs_arr.max()),
            "q05": float(np.quantile(probs_arr, 0.05)),
            "q95": float(np.quantile(probs_arr, 0.95)),
        }
