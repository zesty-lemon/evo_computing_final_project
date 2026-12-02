import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# fixes path issue to let it run from anywhere
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load_results(file_name: str | Path) -> dict:
    """
    Unpickle one saved run and return its results dict
    """
    path = Path(file_name)
    if not path.is_absolute() and not path.exists():
        path = RESULTS_DIR / path

    with open(path, "rb") as f:
        return pickle.load(f)


def load_latest_results(prefix: str = "map_elites") -> dict:
    """
    Unpickle the most recent run in results
    """
    files = sorted(RESULTS_DIR.glob(f"{prefix}_*.pkl"))
    if not files:
        raise FileNotFoundError(f"no {prefix}_*.pkl files in {RESULTS_DIR}")

    return load_results(files[-1])


def plot_heat_map(archive: dict, n_size_bins: int, n_speed_bins: int) -> None:
    """
    Heat map of the archive: body size bin on x, speed bin on y,
    color = fitness of that cell's elite. Empty cells are left blank (NaN).
    """
    # rows = speed bins, columns = size bins; start with every cell empty
    grid = np.full((n_speed_bins, n_size_bins), np.nan)
    for (size_bin, speed_bin), elite in archive.items():
        grid[speed_bin, size_bin] = elite.fitness

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("lightgray") # NA cells

    plt.imshow(grid, origin="lower", cmap=cmap)
    plt.colorbar(label="Fitness")
    plt.xlabel("Body size bin")
    plt.ylabel("Speed bin")
    plt.title("MAP-Elites archive")
    plt.show()


def plot_best_fitness_per_size(archive: dict, n_size_bins: int) -> None:
    """
    Bar chart: for each body size bin, the best fitness found at any speed.
    Shows directly whether being small or big pays off.
    """
    # start every column empty (NaN), then keep the highest fitness seen in it
    best = np.full(n_size_bins, np.nan)
    for (size_bin, _), elite in archive.items():
        # fmax ignores NaN, so the first elite in a column simply replaces it
        best[size_bin] = np.fmax(best[size_bin], elite.fitness)

    plt.bar(range(n_size_bins), best, color="steelblue")
    plt.xticks(range(n_size_bins))
    plt.xlabel("Body size bin")
    plt.ylabel("Best fitness")
    plt.title("Best fitness per body size")
    plt.show()


def plot_fitness_vs_speed(archive: dict) -> None:
    """
    Scatter: one dot per elite, its raw speed descriptor vs its fitness.
    Shows which movement style survives longest.
    """
    speeds = [elite.descriptors[1] for elite in archive.values()]
    fitnesses = [elite.fitness for elite in archive.values()]

    plt.scatter(speeds, fitnesses, color="steelblue")
    plt.xlabel("Speed (cells moved / steps survived)")
    plt.ylabel("Fitness")
    plt.title("Elite fitness vs speed")
    plt.show()


def plot_metrics_history(metrics_history: list) -> None:
    """
    Four small plots of how the archive improved over the run:
    coverage, max fitness, mean fitness and QD-score vs evaluations used.
    Each gets its own plot because their scales are very different.
    """
    evals = [row["evals_used"] for row in metrics_history]

    keys = ["coverage", "max_fitness", "mean_fitness", "qd_score"]
    titles = ["Coverage", "Max fitness", "Mean fitness", "QD-score"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, key, title in zip(axes.flat, keys, titles):
        ax.plot(evals, [row[key] for row in metrics_history], color="steelblue")
        ax.set_title(title)
        ax.set_xlabel("Evaluations")

    fig.suptitle("MAP-Elites progress")
    fig.tight_layout()
    plt.show()


def plot_reevaluation(archive: dict, n_repeats: int = 5) -> None:
    """
    Re-run every elite n_repeats times on new random maps and plot its
    stored (archive) fitness against its average re-run fitness.

    Dots on the dashed line = the elite really is that good.
    Dots far below the line = the elite got lucky with an easy map once.
    """
    # imported here so the other plots still work without minigrid
    from config.environment_constants import GRID_SIZE, N_CHEESE, MAX_STEPS
    from environment.environment_orchestrator import run_simulation_for_individual
    from environment.environment_setup import MouseCheeseEnv

    env = MouseCheeseEnv(env_grid_size=GRID_SIZE, n_cheese=N_CHEESE, max_steps=MAX_STEPS)

    stored = []
    rerun_mean = []
    for elite in archive.values():
        # run a copy so the saved elite's fitness isn't overwritten
        mouse = elite.deep_copy()
        rerun_fitnesses = []
        for _ in range(n_repeats):
            run_simulation_for_individual(mouse, env)
            rerun_fitnesses.append(mouse.fitness)

        stored.append(elite.fitness)
        rerun_mean.append(np.mean(rerun_fitnesses))

    plt.scatter(stored, rerun_mean, color="steelblue")

    # y = x reference line
    top = max(stored)
    plt.plot([0, top], [0, top], linestyle="--", color="gray")

    plt.xlabel("Archive fitness (one lucky-or-not run)")
    plt.ylabel(f"Mean fitness over {n_repeats} new runs")
    plt.title("Are the elites really that good?")
    plt.show()


"""
----- AI Disclaimer -----
This entire plotting script was AI assisted. 

I came up with the idea for the plots and dictated them to Claude,
and tweaked the code it generated.  Design was mine, implementation was 70/30 ai/me. 
"""

def make_plots(prefix: str = "map_elites") -> None:
    """
    Load the latest saved run and make the result plots from it.
    """
    # Load latest results from results archive
    results = load_latest_results(prefix)

    archive = results["archive"]
    metrics_history = results["metrics_history"]
    settings = results["settings"]

    # Pull relavent settings from saved settings
    n_size_bins = settings["n_size_bins"]
    n_speed_bins = settings["n_speed_bins"]

    # Generate Plots
    plot_heat_map(archive, n_size_bins, n_speed_bins)
    plot_best_fitness_per_size(archive, n_size_bins)
    plot_fitness_vs_speed(archive)
    plot_metrics_history(metrics_history)
    plot_reevaluation(archive)


if __name__ == "__main__":
    make_plots()
