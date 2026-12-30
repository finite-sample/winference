<!-- py-canon:title:start -->
# winference: Win rate calibration under non-transitivity
<!-- py-canon:title:end -->

[![CI](https://github.com/finite-sample/winference/actions/workflows/ci.yml/badge.svg)](https://github.com/finite-sample/winference/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/winference.svg)](https://pypi.org/project/winference/)
[![Downloads](https://pepy.tech/badge/winference)](https://pepy.tech/project/winference)
[![Documentation](https://github.com/finite-sample/winference/actions/workflows/docs.yml/badge.svg)](https://finite-sample.github.io/winference/)
[![License](https://img.shields.io/github/license/finite-sample/winference)](https://github.com/finite-sample/winference/blob/main/LICENSE)


<!-- guide-start -->
You use model A. Model B is cheaper or newer. **Can you switch without making
any part of your work worse?**

An overall win rate can't tell you. B can win 52% of all comparisons and still
lose badly on the one type of request that matters most. `compare` checks each
type separately.

```bash
pip install winference
```

```python
import pandas as pd
from winference import compare

# One row per judgment. These made-up counts are (B wins, A wins).
counts = {"billing": (240, 160), "technical": (177, 163), "cancellation": (18, 42)}
judgments = pd.DataFrame(
    [
        {"type": kind, "model_a": "A", "model_b": "B", "winner": winner}
        for kind, wins in counts.items()
        for winner, n in zip("BA", wins)
        for _ in range(n)
    ]
)

result = compare(
    judgments,
    current="A",
    candidate="B",
    by="type",
    mix={"billing": 0.7, "technical": 0.2, "cancellation": 0.1},
)
print(result)
```

```text
B vs A: ROUTE. Keep A for cancellation.

              prompts B wins 95% range   verdict
billing           400    60%   55%-65%  no worse
technical         340    52%   47%-57%  no worse
cancellation       60    30%   20%-43%     worse

On your mix, B wins 55% (52%-59%). Ties count as half a win.
No worse means a win rate above 45%.
```

| Decision | When |
|---|---|
| **Switch** | B is no worse on every type |
| **Stay** | B is worse on every type |
| **Route** | B is no worse on some types and worse on others |
| **Test more** | The data can't tell on at least one type |

"No worse" means the whole range lies above 45%. Change that with `tolerance`,
which is how far below an even split you can accept.

**Your data** needs the columns `model_a`, `model_b`, `winner` (a model name or
`"tie"`) and a type. Add `prompt_id` if a prompt was judged more than once, so
that repeats don't pass for extra evidence. Use the types your business already
cares about.

**What this can't tell you:** a win rate says which answer judges preferred, not
whether either answer was acceptable. B can win most comparisons and still give
a few harmful answers. Test for those separately.

## How did the judge pick the winner?

You can ask an LLM to score each answer separately or show it both answers
and ask which is better. On [SummEval](https://arxiv.org/pdf/2403.16950#page=8),
rankings built from direct comparisons agreed more closely with human ratings
in 14 of 16 combinations of model and criterion. The two exceptions were
both judgments of consistency. Subtracting two separately assigned scores
cannot tell you what the judge would have said with both answers in view.

Record how you obtained the verdicts and how often the judge tied. If you
omit ties, the estimated win rate is conditional on a decision. To measure
agreement with people, use human judgments on the same prompts.

## Advanced: many models

The rest of the package is for comparing three or more models: rankings, win
rates that shift with the mix of prompts, and checks on whether a single
ranking makes sense.

### Who wins, and how often?

Suppose two forecasters both pick A on the same 100 new prompts. One gives A
a 62% chance on every prompt, the other 90%. A wins 62 times. You would learn
nothing about which forecast was better by counting correct picks.

| Forecast for A | Correct picks | Gap from observed win rate | Brier score |
|---|---:|---:|---:|
| 62% | 62/100 | 0 points | 0.2356 |
| 90% | 62/100 | 28 points | 0.3140 |
| 100% | 62/100 | 38 points | 0.3800 |

The gap measures calibration here because each forecast is constant. The
Brier score averages squared errors against the individual wins (1) and losses
(0). Even the forecast that matches the win rate exactly has a positive
Brier score.

```python
import numpy as np
from winference import brier_score, expected_calibration_error

wins = np.repeat([1, 0], [62, 38])
for chance in (0.62, 0.90, 1.00):
    forecast = np.full(wins.size, chance)
    correct = np.mean((forecast > 0.5) == wins)
    gap = expected_calibration_error(forecast, wins)
    print(f"{chance:.0%}  {correct:.0%}  {gap:.0%}  {brier_score(forecast, wins):.4f}")
```

When forecasts vary, compare the average prediction with the observed win
rate among similar forecasts on held-out prompts. Check each task type too.
A can win 90% of coding prompts and 34% of writing prompts. A constant 62%
forecast works on average for an even split. With three coding prompts for
every writing prompt, the win rate rises to 76% if those rates hold.

### The two approaches

With three or more models, A can beat B, B beat C, and C beat A more often
than not. A single Bradley-Terry ranking cannot reproduce all three majorities.
`winference` lets you measure what a ranking leaves out and estimate how win
rates change with the mix of prompts.

#### A) Hodge decomposition → measure what the ranking leaves out

Decomposes the pairwise comparison matrix into:

- **Gradient** (transitive): a potential `s_i` per model such that the
  log-odds ≈ `s_i − s_j`.  These scores give a scalar ranking.
- **Curl** (cyclic): rock-paper-scissors structure that *cannot* be represented
  by any linear ranking. It comes from triangles of observed comparisons.
- **Harmonic** (global): residual flow around gaps in the comparison graph.
  A four-player cycle with neither diagonal observed is entirely harmonic
  when its four directed log odds and counts are equal.

The gradient gives a baseline win probability for each pair. Add the cyclic and harmonic
fractions for the share of comparison-weighted variation outside the ranking.

**Use when:** You want to see which comparisons a single ranking fits poorly.

#### B) Heterogeneous groups → estimate win rates by category

Test whether model strengths differ across prompt categories (math, creative,
coding, ...) using a **likelihood-ratio test**.  Fit Bradley-Terry per category and average the predicted
win rates using the target category shares:

```
P(A > B | π*) = Σ_k  π*_k · σ(θ_{A,k} − θ_{B,k})
```

You can change those shares without refitting if the within-category win
rates carry over and the training data cover each target category.

**Use when:** The task mix changes and you have enough comparisons within each category.

Here is why the mix matters. Both methods below learned from the same balanced
set of simulated comparisons, then predicted new ones.

![Predicted against observed win rates. With the training mix, both methods follow the diagonal. With mostly creative writing, one overall ranking slopes the wrong way and a ranking per type stays on the diagonal.](https://raw.githubusercontent.com/finite-sample/winference/2776ae31ac4a9077a9b705822fc46a185077a72a/docs/prompt_mix.png)

With the same mix, one ranking does fine. When most prompts are creative
writing, it runs backward: pairs it gives a 62% chance win 31% of the time. It
picks 42% of winners, against 67% for a ranking per type. The simulation
gives models very different strengths by type, so this shows what can happen,
not how often it does. `examples/quickstart.py` redraws the figure.

"Do groups differ?" and "does a ranking fit?" are separate questions, so
`GroupTest` reports three checks:

| Check | Question | If it rejects |
|---|---|---|
| `win_rates` | Do groups have different win rates on the pairs they share? | Groups differ. No ranking is assumed. |
| `ranking_fit` | Does a ranking fit within each group? | Do not rely on `group_rankings` or per-group strengths. |
| `group_rankings` | Do rankings differ, assuming rankings hold? | If this alone rejects, either groups differ or no common ranking exists. |

Suppose group X only compares A with B, Y only B with C, and Z only C with A,
and the first model wins 80% each time. The groups may have different
rankings, or all may share the cycle A > B > C > A. `group_rankings` rejects
either way. `win_rates` has zero degrees of freedom and returns
`p_value=None`: the data cannot answer the question. Comparing the same pairs
in several groups can. `.pair_counts()` shows which pairs are shared.

### Example

```python
from winference import (
    TournamentGraph,
    HodgeDecomposition,
    GroupTest,
    GroupCalibrator,
)
from winference.simulate import simulate_llm_arena

# 1. Simulate (or load) arena data
data = simulate_llm_arena()
comparisons = data["comparisons"]  # list of (model_a, model_b, a_wins)
categories = data["categories"]  # list of category labels per comparison
models = data["models"]

# 2. Graph triage: is non-transitivity a problem?
tg = TournamentGraph(models)
for a, b, w in comparisons:
    tg.add_result(a, b, w)

print(tg.summary())
# The default simulation has nontransitivity_index 0.5 and one cyclic triple.

# 3a. Hodge decomposition
hd = HodgeDecomposition(models)
result = hd.fit(tg.win_rate_matrix(), weights=tg.counts)
print(f"Transitive: {result.transitive_variance:.0%}")
print(f"Local cycles:  {result.cyclic_variance:.0%}")
print(f"Global cycles: {result.harmonic_variance:.0%}")

# Win probability implied by the ranking
p = hd.transitive_win_probability("ZetaMath", "DeltaWrite")

# 3b. Group heterogeneity test
groups = sorted(set(categories))
gt = GroupTest(models, groups)
gt.fit(comparisons, categories)
for check, r in gt.test_result()._asdict().items():
    print(check, round(r.statistic, 2), r.df, r.p_value)
# For the default simulation:
#   win_rates       3588.52, df = 30, p ≈ 0     groups differ on shared pairs
#   ranking_fit       30.05, df = 30, p ≈ 0.46  no sign of cycles within groups
#   group_rankings  3585.44, df = 10, p ≈ 0     the rankings differ

# Composable win rates
gc = GroupCalibrator(gt)
p_math_heavy = gc.win_probability(
    "ZetaMath",
    "DeltaWrite",
    target_distribution={"reasoning": 0.7, "creative_writing": 0.15, "coding": 0.15},
)
p_creative_heavy = gc.win_probability(
    "ZetaMath",
    "DeltaWrite",
    target_distribution={"reasoning": 0.15, "creative_writing": 0.7, "coding": 0.15},
)
```

The [full example](https://github.com/finite-sample/winference/blob/main/examples/quickstart.py)
compares forecasts on fresh simulated prompts under four task mixes.

### Can one ranking explain the win rates?

Even with no cycles, the answer can be no. Suppose A beats B 60% of the
time and B beats C 60% of the time. Bradley-Terry multiplies the odds,
so A's odds against C must be 1.5 × 1.5 = 2.25, or a **69.2%** win rate.
If A actually beats C 60% of the time, the ordering is right in all three
matchups and the probabilities cannot all be right.

Look for cycles, compare the global and category-specific predictions on
new prompts, and report how much data each comparison rests on. A noisy
estimate can differ from a model prediction even when the model fits.

<!-- guide-end -->

---

## Other sources of non-transitivity

Non-transitivity in pairwise comparisons doesn't always come from heterogeneous
model strengths.  Before reaching for Hodge or group decomposition, rule out
simpler causes:

| Source | What it is | How to address |
|---|---|---|
| **Judge noise** | LLM judge gives inconsistent verdicts on the same pair | Bayesian calibration (Dawid-Skene, BWRS) |
| **Position bias** | Judge prefers whichever response appears first/second | Randomize presentation order, average both orderings |
| **Style/length bias** | Judge rewards verbosity rather than quality | Regress out length/style features (cf. AlpacaEval 2.0) |
| **Evaluator disagreement** | Individual annotators are transitive, but they disagree with each other (Condorcet cycles) | Compare within and across evaluator groups |
| **Fine-grained interaction** | Strengths differ at sub-category level (algebra vs geometry within "math") | Per-prompt routing rather than aggregate ranking |
| **Context effects** | Evaluation of A vs B depends on what other models were seen | Session-aware experimental design |

`winference` targets the modeling layer (rows 4–5 in the table above). It
assumes you've already addressed measurement issues at the design/preprocessing
level.

---

## API reference

### `compare`
`compare(data, current=, candidate=, by=, mix=None, tolerance=0.05, confidence=0.95)`
- `.decision` — "switch", "stay", "route" or "test more"
- `.by_type` — table of prompts, share, win_rate, low, high and verdict
- `.win_rate`, `.low`, `.high` — the candidate on your whole mix

### `TournamentGraph`
Build a directed tournament graph and compute SCC structure.
- `.add_result(a, b, win)` — record one comparison
- `.strongly_connected_components()` — Tarjan's algorithm
- `.nontransitivity_index()` — fraction of models in non-trivial SCCs
- `.count_cyclic_triples()` — count A>B>C>A cycles
- `.summary()` — quick diagnostic dict

### `BradleyTerry`
Standard BT model via maximum likelihood.
- `.fit(comparisons)` — fit from (a, b, a_wins) triples
- `.win_probability(a, b)` — predicted P(a beats b)
- `.strengths()` — {model: θ}
- `.rank()` — models sorted by strength

### `HodgeDecomposition`
Hodge decomposition of the pairwise log-odds matrix.
- `.fit(W, weights)` — decompose win-rate matrix
- `.transitive_win_probability(a, b)` — P(a>b) from gradient only
- `.worst_pairs(k)` — pairs with largest cyclic residual
- `.summary()` — fractions of squared pairwise log odds. The optional comparison
  counts weight both the fit and these fractions. Unobserved pairs with zero
  count contribute zero.

### `GroupTest`
Likelihood-ratio tests for differences across prompt groups.
- `.fit(comparisons, group_labels)` — fit null + per-group BT
- `.test_result()` — `win_rates`, `ranking_fit` and `group_rankings`, each with
  `statistic`, `df`, `p_value` (None if untestable) and `min_expected` (the
  chi-square approximation is unreliable below about 5)
- `.pair_counts()` — {(a, b): {group: comparisons}}
- `.per_group_strengths()` — {group: {model: θ}}

### `GroupCalibrator`
Composable win rates from per-group BT.
- `.win_probability(a, b, target_distribution)` — composite P(a>b)
- `.sensitivity_analysis(a, b)` — how much does P(a>b) vary with π*?

### Calibration utilities
- `expected_calibration_error(predicted, observed)` — ECE
- `brier_score(predicted, observed)` — Brier score
- `reliability_diagram(predicted, observed, ax=...)` — reliability plot

### Simulators
- `simulate_transitive(...)` — pure BT (no cycles)
- `simulate_heterogeneous(...)` — per-category strengths
- `simulate_rock_paper_scissors(...)` — irreducible cyclic structure
- `simulate_llm_arena(...)` — realistic six-model arena

---

## References

- Jiang, X., Lim, L.-H., Yao, Y., & Ye, Y. (2011). Statistical ranking and combinatorial Hodge theory. *Mathematical Programming*, 127(1), 203–244.
- Dittrich, R., Hatzinger, R., & Katzenbeisser, W. (1998). Modelling the effect of subject-specific covariates in paired comparison studies. *Applied Statistics*, 47(4), 511–525. <!-- codespell:ignore modelling -->
- Xu, Y., Ruis, L., Rocktäschel, T., & Kirk, R. (2025). Investigating non-transitivity in LLM-as-a-Judge. *ICML 2025*.
- Li, X. & Li, S. (2025). Efficient inference for covariate-adjusted Bradley-Terry model with covariate shift. *arXiv:2503.18256*.
- Balduzzi, D., Tuyls, K., Perolat, J., & Graepel, T. (2018). Re-evaluating evaluation. *NeurIPS*.

---

## License

MIT
