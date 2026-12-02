"""
MAP-Elites evolutionary algorithm

Can be run from within this file or as part of a larger experiment
"""
import math
import pickle
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from config.environment_constants import N_CHEESE, MAX_STEPS, GRID_SIZE
from config.individual_constants import SIZE_START
from environment.environment_orchestrator import run_simulation_for_individual, \
    run_demo_simulation_for_single_individual
from environment.environment_setup import MouseCheeseEnv
import environment.environment_setup as environment_setup
from representations.individual import Individual

# Typing Hints for Archive & Cell
# A cell in the map: (size bin, speed bin)
Cell = Tuple[int, int]

# The archive: cell -> the elite currently occupying it
Archive = Dict[Cell, Individual]


# ----- Main algorithm -----
def mutate(individual: Individual,
           sigma: float,
           p_mutate: float,
           size_sigma: float) -> None:
    """

    :param individual:
    :param sigma: How far each changed weight moves
    :param p_mutate: Percentage of genes to mutate
    :param size_sigma: Seperate sigma for body size - how far it moves when it mutates
    :return:
    """
    rng = np.random.default_rng()

    # genome is changed in place
    genome = individual.genome
    # go through all the genes & mutate them
    for i in range(0,len(genome)):
        # probability of gene being mutated is p_mutate
        if random.random() < p_mutate:
            if i == SIZE_START:
                noise_val = rng.normal(loc=0.0, scale=size_sigma, size=None)
                genome[i] = genome[i] + noise_val
            else:
                # get Gaussian noise & add it to the gene
                noise_val = rng.normal(loc=0.0, scale=sigma, size=None)
                genome[i] = genome[i] + noise_val

    # clip the size genome
    genome[SIZE_START] = max(0, min(genome[SIZE_START], 1))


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


def is_new_individual_better(new_individual: Individual, existing_individual: Individual) -> bool:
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
    if indiv_to_compare is None:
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


def compute_metrics(archive: Archive,
                    n_size_bins: int,
                    n_speed_bins: int,
                    evals_used: int) -> dict:
    """
    One row of the metrics history pulled from the archive

    evals_used    evaluations used so far (the x-axis for plots)
    coverage      filled cells / total cells, in [0, 1]
    max_fitness   best elite's fitness
    mean_fitness  average fitness over filled cells
    qd_score      sum of fitness over filled cells
    """
    fitnesses = [elite.fitness for elite in archive.values()]
    total_cells = n_size_bins * n_speed_bins

    return {
        "evals_used": evals_used,
        "coverage": len(archive) / total_cells,
        "max_fitness": max(fitnesses),
        "mean_fitness": sum(fitnesses) / len(fitnesses),
        "qd_score": sum(fitnesses),
    }


def map_elites_algorithm(env: MouseCheeseEnv,
                         n_init: int = 100,
                         batch_size: int = 100,
                         eval_budget: int = 20_000,
                         n_size_bins: int = 10,
                         n_speed_bins: int = 10,
                         sigma: float = 0.1,
                         p_mutate: float = 0.2,
                         size_sigma: float = 0.05,
                         debug_mode: bool = True) -> Tuple[Archive, List[dict]]:

    """
    Batched MAP-Elites.

    Initialize the archive with n_init random individuals, then repeatedly
    make batch_size children from uniformly chosen elites, evaluate them,
    and try to insert each one, until eval_budget individuals have been
    evaluated (initialization included). Log metrics once per batch.

    Returns (archive, metrics_history), where metrics_history has one
    compute_metrics row per batch.
    """

    # create & evaluate first generation of individuals and assign them to the archive
    archive = initialize_and_create_archive(env= env,
                                            n_size_bins=n_size_bins,
                                            n_speed_bins=n_speed_bins,
                                            n_init=n_init)
    if debug_mode:
        pretty_print_archive(archive, n_speed_bins=n_speed_bins, n_size_bins=n_size_bins)

    evals_used = n_init

    # first row: the archive right after initialization
    metrics_history: List[dict] = [
        compute_metrics(archive, n_size_bins, n_speed_bins, evals_used)
    ]

    num_batches = math.ceil((eval_budget - evals_used) / batch_size)

    # while we still have compute budget remaining
    for _ in tqdm(range(num_batches), desc="Evaluating", unit = "batches", disable=not debug_mode):
        parents: List[Individual] = []
        archive_list = list(archive.values())

        # pull a batch of random parents to mutate
        for _ in range(0,batch_size):
            parents.append(random.choice(archive_list))

        # have every parent create, mutate & evaluate a child
        for parent in parents:
            # create a new child from the parent
            child = parent.deep_copy()
            child.fitness = None
            child.descriptors = None

            # mutate the child
            mutate(individual=child,
                   sigma=sigma,
                   p_mutate=p_mutate,
                   size_sigma=size_sigma)

            # evaluate & attempt insert on the child
            evaluate(mouse=child,env=env)
            try_insert(archive=archive, mouse=child, n_size_bins=n_size_bins,n_speed_bins=n_speed_bins)

        evals_used += batch_size

        # one row per batch
        metrics_history.append(
            compute_metrics(archive, n_size_bins, n_speed_bins, evals_used)
        )

    return archive, metrics_history


def get_best_individual_fitness_from_archive(archive: Archive) -> Tuple[float, Individual]:
    """Return (fitness, individual) for the highest-fitness elite in the archive."""
    top_individual = max(archive.values(), key=lambda p: p.fitness)
    top_fitness = top_individual.fitness

    # fix type check error on fitness maybe being none (but it should never be none)
    if top_fitness is None:
        raise ValueError("archive contains an unevaluated individual")

    return top_fitness, top_individual


def save_results(archive: Archive,
                 metrics_history: List[dict],
                 settings: dict) -> Path:

    # results/ next to evolutionary_algorithms/, regardless of where the script is run from
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = results_dir / f"map_elites_{timestamp}.pkl"

    with open(path, "wb") as f:
        pickle.dump({"archive": archive,
                     "metrics_history": metrics_history,
                     "settings": settings}, f)

    return path


def run_map_elites_algorithm(n_init: int = 100,
                             batch_size: int = 100,
                             eval_budget: int = 20_000,
                             n_size_bins: int = 10,
                             n_speed_bins: int = 10,
                             sigma: float = 0.1,
                             p_mutate: float = 0.2,
                             size_sigma: float = 0.05,
                             num_cheese: int = N_CHEESE,
                             grid_size: int = GRID_SIZE,
                             max_steps: int = MAX_STEPS,
                             show_demos: bool = True,
                             persist_results: bool = True,
                             debug_mode: bool = True) -> Tuple[Archive, List[dict]]:
    """
    Run MAP-Elites end to end with the given run settings: build the env,
    evolve, print the archive, demo a random and the best mouse, and save
    the results to results/.
    """
    env = MouseCheeseEnv(env_grid_size=grid_size,
                         n_cheese=num_cheese,
                         max_steps=max_steps)

    archive, results = map_elites_algorithm(env=env,
                                            n_init=n_init,
                                            batch_size=batch_size,
                                            eval_budget=eval_budget,
                                            n_size_bins=n_size_bins,
                                            n_speed_bins=n_speed_bins,
                                            sigma=sigma,
                                            p_mutate=p_mutate,
                                            size_sigma=size_sigma,
                                            debug_mode=debug_mode)

    if debug_mode:
        pretty_print_archive(archive, n_size_bins=n_size_bins, n_speed_bins=n_speed_bins)

    top_fitness, best_individual = get_best_individual_fitness_from_archive(archive)

    if show_demos:
        # initially show typical random individual
        run_demo_simulation_for_single_individual(window_caption="Typical Random Individual")

        # then show best performing individual
        run_demo_simulation_for_single_individual(individual=best_individual.deep_copy(), # REALLY IMPORTANT otherwise fitness of best individual is changed by running it
                                                  window_caption="Highest Fitness Individual")
    if debug_mode:
        print(f"Top Fitness: {top_fitness}, Body Size: {best_individual.get_body_size():.2f}")

    # ----- save results for plotting later -----
    if persist_results:
        settings = {
            "n_init": n_init,
            "batch_size": batch_size,
            "eval_budget": eval_budget,
            "n_size_bins": n_size_bins,
            "n_speed_bins": n_speed_bins,
            "sigma": sigma,
            "p_mutate": p_mutate,
            "size_sigma": size_sigma,
            "grid_size": grid_size,
            "n_cheese": num_cheese,
            "reward_energy": environment_setup.REWARD_ENERGY,
            "max_steps": max_steps
        }
        path = save_results(archive, results, settings)
        if debug_mode:
            print(f"Results saved to {path}")

    return archive, results


if __name__ == "__main__":
    run_map_elites_algorithm(show_demos=True)


"""
Todo:

parameter sweep things like p_mutate

Save graphs etc. 

Then change setup and see if mice adapt to new environment

Last Step
show first individual & improved individual

Use an actual mouse sprite instead of an arrow

"""