"""
Grid Search Experiment

Perform a grid search on Map Elites to determine the ideal values for "sigma", "p_mutate", & "size_sigma".

1 method - pretty_print_grid_search_results() was AI generated, the rest was by hand

"""

import pickle
from pathlib import Path

from sklearn.model_selection import ParameterGrid
from tqdm import tqdm

from evolutionary_algorithms.map_elites_algorithm import run_map_elites_algorithm

# results/grid_search_results/, regardless of where the script is run from
GRID_SEARCH_DIR = Path(__file__).resolve().parent.parent / "results" / "grid_search_results"


def save_grid_search_results(grid_search_results: dict) -> Path:
    GRID_SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    path = GRID_SEARCH_DIR / "grid_search_results.pkl"

    with open(path, "wb") as f:
        pickle.dump(grid_search_results, f)

    return path


def load_grid_search_results() -> dict:
    """Unpickle results/grid_search_results/grid_search_results.pkl."""
    with open(GRID_SEARCH_DIR / "grid_search_results.pkl", "rb") as f:
        return pickle.load(f)


def pretty_print_grid_search_results(grid_search_results: dict) -> None:
    """
    Print the grid search as a table ranked best to worst by QD-score,
    then the average QD-score for each value of each parameter, which
    shows which parameter actually matters.

    ------ Method was AI generated to assist in visualizing ------
    """
    best_score = max(grid_search_results.values())

    # ----- ranked table -----
    ranked = sorted(grid_search_results.items(), key=lambda item: item[1], reverse=True)

    print()
    print(f"{'rank':>4}  {'sigma':>6}  {'p_mutate':>8}  {'size_sigma':>10}  {'QD-score':>9}  {'% of best':>9}")
    print("-" * 55)
    for rank, ((sigma, p_mutate, size_sigma), qd_score) in enumerate(ranked, start=1):
        print(f"{rank:>4}  {sigma:>6}  {p_mutate:>8}  {size_sigma:>10}  "
              f"{qd_score:>9.0f}  {100 * qd_score / best_score:>8.1f}%")

    # ----- average QD-score per parameter value -----
    # position of each parameter inside the (sigma, p_mutate, size_sigma) key
    parameter_names = ["sigma", "p_mutate", "size_sigma"]

    print()
    print("Average QD-score for each parameter value:")
    for index, name in enumerate(parameter_names):
        values = sorted({key[index] for key in grid_search_results})
        averages = []
        for value in values:
            scores = [score for key, score in grid_search_results.items() if key[index] == value]
            averages.append(f"{value} -> {sum(scores) / len(scores):.0f}")
        print(f"  {name:>10}:  " + "   ".join(averages))
    print()


def perform_grid_search_on_map_elites() -> None:
    grid_search_results = {}

    space = {
        # step size for weight genes
        "sigma": [0.03, 0.1, 0.3],
        # probability each gene mutates
        "p_mutate": [0.05, 0.2, 0.5],
        # step size for body size
        "size_sigma": [0.02, 0.05, 0.1],
    }

    grid = ParameterGrid(space)

    for params in tqdm(grid, desc="Performing Grid Search", unit=" combinations"):
        archive, results = run_map_elites_algorithm(sigma=params['sigma'],
                                                    p_mutate=params['p_mutate'],
                                                    size_sigma=params['size_sigma'],
                                                    show_demos=False,
                                                    persist_results=False,
                                                    debug_mode=False)

        qd_score = sum([elite.fitness for elite in archive.values()])

        key = (params['sigma'], params['p_mutate'], params['size_sigma'])
        grid_search_results[key] = qd_score

        save_grid_search_results(grid_search_results)


if __name__ == "__main__":
    perform_grid_search_on_map_elites()
    pretty_print_grid_search_results(load_grid_search_results())