"""
Plot Results from experiments
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# fixes path issue to let it run from anywhere
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
GRID_SEARCH_FILE = RESULTS_DIR / "grid_search_results" / "grid_search_results.pkl"


def save_plot(plot_name: str, title_prefix: str) -> Path:
    """
    Save the current figure to results/plots/<title_prefix>_<plot_name>.png
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # "Scenario A: Smaller Cheeses" -> "Scenario_A_Smaller_Cheeses"
    safe_prefix = "_".join("".join(c if c.isalnum() else " " for c in title_prefix).split())
    file_name = f"{safe_prefix}_{plot_name}.png" if safe_prefix else f"{plot_name}.png"

    path = PLOTS_DIR / file_name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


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


def plot_heat_map(archive: dict, n_size_bins: int, n_speed_bins: int, title_prefix: str) -> None:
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
    plt.title(f"{title_prefix} MAP-Elites archive")
    save_plot("heat_map", title_prefix)


def plot_best_fitness_per_size(archive: dict, n_size_bins: int, title_prefix: str) -> None:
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
    plt.title(f"{title_prefix} Best fitness per body size")
    save_plot("best_fitness_per_size", title_prefix)


def plot_fitness_vs_speed(archive: dict, title_prefix: str) -> None:
    """
    Scatter: one dot per elite, its raw speed descriptor vs its fitness.
    Shows which movement style survives longest.
    """
    speeds = [elite.descriptors[1] for elite in archive.values()]
    fitnesses = [elite.fitness for elite in archive.values()]

    plt.scatter(speeds, fitnesses, color="steelblue")
    plt.xlabel("Speed (cells moved / steps survived)")
    plt.ylabel("Fitness")
    plt.title(f"{title_prefix} Elite fitness vs speed")
    save_plot("fitness_vs_speed", title_prefix)


def plot_metrics_history(metrics_history: list, title_prefix: str) -> None:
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

    fig.suptitle(f"{title_prefix} MAP-Elites progress")
    fig.tight_layout()
    save_plot("metrics_history", title_prefix)


def plot_grid_search_table(top_n: int = 10, title_prefix: str = "") -> Path:
    """
    -----> AI GENERATED METHOD <------

    Summary table of the hyperparameter grid search, saved as a PNG.

    Loads results/grid_search_results/grid_search_results.pkl, a dict of
    (sigma, p_mutate, size_sigma) -> final QD-score, ranks the settings
    best to worst, and draws the top_n as a table. The best (chosen)
    setting is highlighted.
    """
    with open(GRID_SEARCH_FILE, "rb") as f:
        grid_search_results = pickle.load(f)

    ranked = sorted(grid_search_results.items(), key=lambda item: item[1], reverse=True)
    best_score = ranked[0][1]

    column_labels = ["Rank", "σ", "p_mutate", "σ_size", "QD-score", "% of best"]
    rows = []
    for rank, ((sigma, p_mutate, size_sigma), qd_score) in enumerate(ranked[:top_n], start=1):
        rows.append([str(rank), str(sigma), str(p_mutate), str(size_sigma),
                     f"{qd_score:,.0f}", f"{100 * qd_score / best_score:.1f}%"])

    # height grows with the number of rows so the table never gets squashed
    fig, ax = plt.subplots(figsize=(7, 0.4 * (len(rows) + 2)))
    ax.axis("off")

    table = ax.table(cellText=rows, colLabels=column_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)

    # bold gray header row, chosen (rank 1) setting highlighted
    for col in range(len(column_labels)):
        table[0, col].set_text_props(weight="bold")
        table[0, col].set_facecolor("lightgray")
        table[1, col].set_facecolor("lightsteelblue")

    ax.set_title(f"{title_prefix} Grid search: top {len(rows)} of {len(ranked)} settings by QD-score".strip())
    return save_plot("grid_search_table", title_prefix)



"""
----- AI Disclaimer -----
This entire plotting script was AI assisted. 

I came up with the idea for the plots and dictated them to Claude,
and tweaked the code it generated.  Design was mine, implementation was 60/40 ai/me. 
"""

def make_plots(prefix: str = "map_elites", title_prefix: str = "") -> None:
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
    plot_heat_map(archive, n_size_bins, n_speed_bins, title_prefix)
    plot_best_fitness_per_size(archive, n_size_bins, title_prefix)
    plot_fitness_vs_speed(archive, title_prefix)
    plot_metrics_history(metrics_history, title_prefix)


if __name__ == "__main__":
    make_plots()
