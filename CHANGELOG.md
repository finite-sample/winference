# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## 0.3.0 - 2027-01-02

- Require Python 3.14 or later. On earlier Python versions, use 0.2.0 if compatible.
- Minimum runtime dependencies are matplotlib 3.10.7, numpy 2.3.2, pandas 2.3.3, scikit-learn 1.10.0, scipy 1.16.1.

### Changed

- `GroupTest.test_result` returns three checks in place of one dict:
  `win_rates` (do groups differ on shared pairs), `ranking_fit` (does a ranking
  fit within each group) and `group_rankings` (the previous test, which assumes
  rankings hold). `reject_at_05` is gone. An untestable check has a `p_value`
  of None, where the previous result was 1.0.
- `GroupTest.fit` rejects a model compared with itself.

### Added

- `compare`, which checks whether one model can replace another without losing
  on any type of prompt, and recommends switching, staying, routing or testing
  more. It accepts ties and repeated judgments of a prompt.
- `GroupTest.pair_counts`, the number of comparisons per pair and group.

### Fixed

- Count only estimable differences in the group test's degrees of freedom.
- Detect groups with opposite cycles, which previously gave a p-value of 1.
- Count forecasts of 100% in calibration error and reliability diagrams.
  Plot each bin at its mean forecast and reject invalid probability or outcome
  vectors before computing a score.

## 0.2.0 - 2026-11-20

### Added

- `GroupTest.group_labels`, a read-only view of the group label attached to
  each fitted comparison.

### Changed

- Adopted the py-canon fleet standard: shared reusable CI, docs and release
  workflows, ruff/pyright/pydoclint configuration, and a `src/` layout.

### Fixed

- Weight the Hodge variance fractions by the comparison counts used to fit
  the ranking. Pairs with zero count contribute zero to the reported fractions.
- Separate local triangle flow from global harmonic flow when some
  pairs have no comparisons. The sum of both variance fractions measures
  variation outside the fitted ranking.

## 0.1.0 - 2026-03-08

### Added

- Initial release: Bradley-Terry fitting, Hodge decomposition of pairwise
  comparison matrices, heterogeneous group testing with per-group calibration,
  tournament-graph diagnostics, calibration metrics and simulation helpers.
