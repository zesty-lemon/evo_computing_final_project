"""
Perform a grid search on Map Elites to determine the ideal values for "sigma", "p_mutate", & "size_sigma".
"""

from sklearn.model_selection import ParameterGrid

def perform_grid_search_on_map_elites() -> None:
    space = {
        # step size for weight genes
        "sigma": [0.03, 0.1, 0.3],
        # probability each gene mutates
        "p_mutate": [0.05, 0.2, 0.5],
        # step size for body size
        "size_sigma": [0.02, 0.05, 0.1],
    }

    grid = ParameterGrid(space)

    for params in grid:
        print(params)

if __name__ == "__main__":
    perform_grid_search_on_map_elites()