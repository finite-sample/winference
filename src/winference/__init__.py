"""winference: compare models from pairwise judgments.

Start with ``compare``: can one model replace another without making any type
of prompt worse? For many models, the package also provides Bradley-Terry
rankings, tests for differences across prompt groups, and a Hodge decomposition
that measures what a ranking leaves out.
"""

from importlib.metadata import version

from winference.bradley_terry import BradleyTerry
from winference.calibration import (
    brier_score,
    expected_calibration_error,
    log_loss,
    reliability_diagram,
)
from winference.groups import GroupCalibrator, GroupTest
from winference.hodge import HodgeDecomposition
from winference.simulate import (
    simulate_heterogeneous,
    simulate_rock_paper_scissors,
    simulate_transitive,
)
from winference.switching import Comparison, compare
from winference.tournament import TournamentGraph

__version__ = version("winference")

__all__ = [
    "BradleyTerry",
    "Comparison",
    "GroupCalibrator",
    "GroupTest",
    "HodgeDecomposition",
    "TournamentGraph",
    "brier_score",
    "compare",
    "expected_calibration_error",
    "log_loss",
    "reliability_diagram",
    "simulate_heterogeneous",
    "simulate_rock_paper_scissors",
    "simulate_transitive",
]
