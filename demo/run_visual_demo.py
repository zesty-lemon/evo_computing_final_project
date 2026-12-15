"""
Code to capture a random and improved individual for a demo.  Requires map_elites_algorithm to already
have been run.
"""
import time
from pathlib import Path

from environment.environment_orchestrator import run_demo_simulation_for_single_individual
from evolutionary_algorithms.map_elites_algorithm import get_best_individual_fitness_from_archive
from utility.plotting_util import RESULTS_DIR, load_results, load_latest_results


def run_visual_demo(file_name: str | Path = None):
    # ----- Decant most recent run -----
    if file_name:
        results = load_results(file_name=file_name)
    else:
        results = load_latest_results()

    archive = results['archive']
    metrics_history = results['metrics_history']
    settings = results['settings']

    _, best_individual = get_best_individual_fitness_from_archive(archive)

    # Run demo for random first
    time.sleep(0)
    # run_demo_simulation_for_single_individual(window_caption="Typical Random Individual")

    # Run demo for best individual
    run_demo_simulation_for_single_individual(individual=best_individual.deep_copy(),
                                              # DEEP COPY REALLY IMPORTANT otherwise fitness of best individual is changed by running it
                                              window_caption="Highest Fitness Individual")

if __name__ == "__main__":
    run_visual_demo("map_elites_20261206_121147.pkl")