"""
MAP-Elites for the mouse foraging project.

See documentation/map_elites_overview.md (sections 4, 5, 7 and 10) for the
algorithm, the replacement rule, the batched loop, and the metrics.
"""
from typing import Dict, List, Sequence, Tuple

from environment.environment_setup import MouseCheeseEnv
from representations.individual import Individual

# A cell in the map: (size bin, speed bin)
Cell = Tuple[int, int]

# The archive: cell -> the elite currently occupying it
Archive = Dict[Cell, Individual]


# ----- Binning -----

def bin_value(value: float, n_bins: int) -> int:
    """
    Map a descriptor value in [0, 1] to a bin index in [0, n_bins - 1].
    A value of exactly 1.0 must land in the last bin.
    """
    raise NotImplementedError


def descriptors_to_cell(descriptors: Tuple[float, float],
                        n_size_bins: int,
                        n_speed_bins: int) -> Cell:
    """Map (body_size, speed) descriptors to the (size bin, speed bin) cell."""
    raise NotImplementedError


# ----- Archive -----

def try_insert(archive: Archive,
               individual: Individual,
               n_size_bins: int,
               n_speed_bins: int) -> bool:
    """
    The replacement rule. Put an evaluated individual into its cell if the
    cell is empty or the individual's fitness beats the current elite.

    Returns True if the individual was inserted, False if it was discarded.
    """
    raise NotImplementedError


# ----- Variation -----

def mutate(individual: Individual,
           sigma: float,
           p_mutate: float,
           size_sigma: float) -> None:
    """
    Gaussian mutation, in place, on the given individual's genome.
    The body size gene uses size_sigma and must stay in [0, 1].
    Use the same operator for the GA so the comparison is fair.
    """
    raise NotImplementedError


def make_child(parent: Individual,
               sigma: float,
               p_mutate: float,
               size_sigma: float) -> Individual:
    """
    Create a new, unevaluated child from a parent: a deep copy with fitness
    and descriptors reset to None, then mutated. The parent must not change.
    """
    raise NotImplementedError


def select_parent(archive: Archive) -> Individual:
    """Pick one elite uniformly at random from the archive (fitness is ignored)."""
    raise NotImplementedError


# ----- Evaluation -----

def evaluate(individual: Individual,
             env: MouseCheeseEnv,
             seeds: Sequence[int]) -> None:
    """
    Run the individual once per seed and store the mean fitness and mean
    descriptors on it (individual.fitness, individual.descriptors).
    """
    raise NotImplementedError


def evaluate_population(population: List[Individual],
                        env: MouseCheeseEnv,
                        seeds: Sequence[int]) -> None:
    """Evaluate every individual in the list (see evaluate)."""
    raise NotImplementedError


# ----- Metrics -----

def compute_metrics(archive: Archive,
                    n_size_bins: int,
                    n_speed_bins: int,
                    evals_used: int) -> dict:
    """
    One row of logging for the current state of the archive:
    evaluations used, coverage, max fitness, mean fitness, and QD-score.
    """
    raise NotImplementedError


# ----- Main algorithm -----

def initialize_archive(env: MouseCheeseEnv,
                       seeds: Sequence[int],
                       n_init: int,
                       n_size_bins: int,
                       n_speed_bins: int) -> Archive:
    """
    Create n_init random individuals, evaluate them, and insert them into a
    new, empty archive. Returns the archive.
    """
    raise NotImplementedError


def map_elites_algorithm(env: MouseCheeseEnv,
                         seeds: Sequence[int] = (0,),
                         n_init: int = 100,
                         batch_size: int = 100,
                         eval_budget: int = 20_000,
                         n_size_bins: int = 10,
                         n_speed_bins: int = 10,
                         sigma: float = 0.1,
                         p_mutate: float = 0.2,
                         size_sigma: float = 0.05) -> Tuple[Archive, List[dict]]:
    """
    Batched MAP-Elites.

    Initialize the archive with n_init random individuals, then repeatedly
    make batch_size children from uniformly chosen elites, evaluate them,
    and try to insert each one, until eval_budget individuals have been
    evaluated (initialization included). Log metrics once per batch.

    Returns (archive, metrics_history), where metrics_history has one
    compute_metrics row per batch.
    """
    raise NotImplementedError
