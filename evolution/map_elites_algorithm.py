"""
MAP-Elites for the mouse foraging project.

See documentation/map_elites_overview.md (sections 4, 5, 7 and 10) for the
algorithm, the replacement rule, the batched loop, and the metrics.
"""
from typing import Dict, List, Tuple

from config.environment_constants import N_CHEESE, MAX_STEPS, GRID_SIZE
from environment.environment_orchestrator import run_simulation_for_individual
from environment.environment_setup import MouseCheeseEnv
from representations.individual import Individual

# Typing Hints for Archive & Cell
# A cell in the map: (size bin, speed bin)
Cell = Tuple[int, int]

# The archive: cell -> the elite currently occupying it
Archive = Dict[Cell, Individual]


# ----- Main algorithm -----

def bin_value(value: float, n_bins: int) -> int:
    """
    Map a descriptor value in [0, 1] to a bin index in [0, n_bins - 1].
    """
    index = int(value * n_bins)          # int() rounds down for non-negative values
    return max(0, min(index, n_bins - 1))


def get_cell_for_individual(mouse: Individual,
                            n_size_bins: int,
                            n_speed_bins: int) -> Cell:
    """
    Pull descriptors from individual and bin to a cell
    """
    size, speed = mouse.descriptors
    speed_bin = bin_value(speed, n_speed_bins)
    size_bin = bin_value(size, n_size_bins)

    return (size_bin, speed_bin)


def is_new_individual_better(new_individual: Individual, existing_individual) -> bool:
    """
    Does new individual have a higher fitness than the old individual?
    :param new_individual:
    :param existing_individual:
    :return:
    """
    new_fitness = new_individual.fitness
    existing_fitness = existing_individual.fitness

    if new_fitness > existing_fitness:
        return True
    else:
        return False


def try_insert(archive: Archive,
               mouse: Individual,
               n_size_bins: int,
               n_speed_bins: int
               ) -> None:

    # retrieve the size, speed cell for this individual
    cell_to_insert = get_cell_for_individual(mouse = mouse,
                                             n_size_bins=n_size_bins,
                                             n_speed_bins=n_speed_bins)

    # compare this individual with individual in archive (if it exists)
    indiv_to_compare = archive.get(cell_to_insert)

    # if this individual is unseen or performs better, insert into the archive
    if indiv_to_compare == None:
        archive[cell_to_insert] = mouse
    elif is_new_individual_better(mouse, indiv_to_compare):
        archive[cell_to_insert] = mouse


def evaluate(mouse: Individual, env: MouseCheeseEnv) -> None:
    """
    Evaluates a mouse in a given env.  Fitness/descriptors are stored inside the mouse
    :param mouse: Mouse to be evaluated
    :param env: Instantiated env to be used
    :return: None
    """
    run_simulation_for_individual(individual=mouse,
                                  env=env)


def initialize_and_create_archive(env: MouseCheeseEnv,
                                  n_init: int,
                                  n_size_bins: int,
                                  n_speed_bins: int) -> Archive:
    """
    Create n_init random individuals, evaluate them, and insert them into a
    new, empty archive. Returns the archive.
    """

    # Initial Random Population
    initial_population = [Individual() for _ in range(n_init)]

    archive: Archive = {}

    # evaluate whole population & persist in archive if performance is better than previous
    for mouse in initial_population:
        evaluate(mouse, env)
        try_insert(archive, mouse, n_size_bins, n_speed_bins)

    return archive


def pretty_print_archive(archive: Archive,
                         n_size_bins: int,
                         n_speed_bins: int) -> None:
    """
    -----> AI GENERATED METHOD USED IN DEBUGGING <------

    Print the archive as a grid: body size bins left to right, speed bins
    bottom to top (like the heat map). Each filled cell shows its elite's
    fitness, rounded to a whole number; empty cells show '.'.
    Ends with a one-line summary: coverage, max, mean, and QD-score.
    """
    cell_width = 5

    print()
    print("speed")
    # highest speed bin first, so speed increases upward
    for speed_bin in reversed(range(n_speed_bins)):
        row = ""
        for size_bin in range(n_size_bins):
            elite = archive.get((size_bin, speed_bin))
            if elite is None:
                row += ".".rjust(cell_width)
            else:
                row += f"{elite.fitness:.0f}".rjust(cell_width)
        print(f"{speed_bin:>3} |{row}")

    # x-axis: a line, then the size bin numbers
    print("    +" + "-" * (cell_width * n_size_bins))
    axis = "".join(str(size_bin).rjust(cell_width) for size_bin in range(n_size_bins))
    print(f"     {axis}   body size")

    # summary
    total_cells = n_size_bins * n_speed_bins
    fitnesses = [elite.fitness for elite in archive.values()]
    if fitnesses:
        print(f"\ncells filled: {len(archive)}/{total_cells} "
              f"({100 * len(archive) / total_cells:.0f}%)  "
              f"max: {max(fitnesses):.1f}  "
              f"mean: {sum(fitnesses) / len(fitnesses):.1f}  "
              f"QD-score: {sum(fitnesses):.0f}")
    else:
        print(f"\ncells filled: 0/{total_cells} (archive is empty)")
    print()


def map_elites_algorithm(env: MouseCheeseEnv,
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

    archive = initialize_and_create_archive(env= env,
                                            n_size_bins=n_size_bins,
                                            n_speed_bins=n_speed_bins,
                                            n_init=n_init)

    pretty_print_archive(archive, n_speed_bins=n_speed_bins, n_size_bins=n_size_bins)

    evals_used = n_init

    """
    while evals_used > eval_budget:
        evals_used += batch_size
    """

    # junk temp return for now
    metrics_history: List[dict] = []
    return archive, metrics_history


def run_map_elites_algorithm():
    env = MouseCheeseEnv(env_grid_size=GRID_SIZE,
                         n_cheese=N_CHEESE,
                         max_steps=MAX_STEPS)

    archive, results = map_elites_algorithm(env=env)

    print("Done")

if __name__ == "__main__":
    run_map_elites_algorithm()