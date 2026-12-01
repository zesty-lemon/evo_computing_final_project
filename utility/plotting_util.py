import pickle
from pathlib import Path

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


def make_plots(prefix: str = "map_elites") -> None:
    """
    Load the latest saved run and make the result plots from it.
    """
    results = load_latest_results(prefix)

    archive = results["archive"]
    metrics_history = results["metrics_history"]
    settings = results["settings"]

    n_size_bins = settings["n_size_bins"]
    n_speed_bins = settings["n_speed_bins"]

    # TODO: plots
    pass


if __name__ == "__main__":
    make_plots()
