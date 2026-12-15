"""
Experiment with 2 scenarios.

This experiment is designed to show that the map_elites evolutionary algorithm
is indeed evolving mice that adapt to their environment by changing the size and quantity of cheese
to show that the mice evolve differently.

Scenario A: More Smaller Cheeses. N_CHEESE = 30, REWARD_ENERGY = 3.0, total energy from food is 90.

Scenario B: Fewer Bigger Cheeses. N_CHEESE = 6, REWARD_ENERGY = 15, total energy from food is 90.

Values are injected by changing environmental constants.  This is used to avoid a large refactor to pass
values down to multiple classes.
"""
from evolutionary_algorithms.map_elites_algorithm import run_map_elites_algorithm
from utility.plotting_util import make_plots
import environment.environment_setup as environment_setup


def run_cheese_experiment() -> None:
    # Scenario A:
    print("START Scenario A: Frequent Small Cheeses")
    environment_setup.REWARD_ENERGY = 3.0
    run_map_elites_algorithm(eval_budget=50000, num_cheese=30, show_demos=False)
    make_plots(title_prefix="Scenario A: Smaller Cheeses")
    print("COMPLETE Scenario A: Frequent Small Cheeses")

    # Scenario B:
    print("START Scenario B: Sparse Large Cheeses")
    environment_setup.REWARD_ENERGY = 15.0
    run_map_elites_algorithm(eval_budget=50000, num_cheese=6, show_demos=False)
    make_plots(title_prefix="Scenario B: Larger Cheeses")
    print("COMPLETE Scenario B: Sparse Large Cheeses")

if __name__ == "__main__":
    run_cheese_experiment()

