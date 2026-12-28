# Just a quick script to help me process the experiments

import re
import statistics
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / Path("results")

EXPERIMENT_ORDER = [
    "baseline",
    "latent_8",
    "latent_12",
    "latent_32",
    "latent_64",
    "batch_2048",
    "batch_4096",
    "batch_6144",
    "batch_16384",
    "batch_40960",
    "batch_8192_preload_2x",
]


def get_setting(text: str, name: str) -> str:
    match = re.search(rf"^{re.escape(name)}:\s+(\S+)$", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Missing setting: {name}")
    return match.group(1)


runs = defaultdict(list)

# Parse all files
for log_path in sorted(RESULTS_DIR.glob("*/*_metadata.log")):
    text = log_path.read_text(encoding="utf-8")
    experiment = log_path.parent.name

    stop_match = re.search(
        r"^Stopping here at epoch (\d+):",
        text,
        re.MULTILINE,
    )
    if stop_match is not None:
        epochs = int(stop_match.group(1)) + 1
    else:
        epochs = 250

    training_time = re.search(
        r"Model training\.\n.*?^Took:\s+([\d.]+) seconds\.",
        text,
        re.MULTILINE | re.DOTALL,
    )

    if epochs == 0 or training_time is None:
        raise ValueError(f"Could not parse training results from {log_path}")

    runs[experiment].append(
        {
            "latent": int(get_setting(text, "latent-dim")),
            "batch": int(get_setting(text, "batch-size")),
            "epochs": epochs,
            "seconds": float(training_time.group(1)),
        }
    )

# Generate table from parsed data
print("| Experiment | Latent | Batch | Epochs: median (min–max) | Median training time | Mean training time |"
"Avg. sec/epoch |")
print("|---|---:|---:|---:|---:|---:|---:|")

for experiment in EXPERIMENT_ORDER:
    experiment_runs = runs[experiment]

    if not experiment_runs:
        raise ValueError(f"No logs found for {experiment}")

    latent = experiment_runs[0]["latent"]
    batch = experiment_runs[0]["batch"]
    epochs = [run["epochs"] for run in experiment_runs]
    seconds = [run["seconds"] for run in experiment_runs]

    median_epochs = statistics.median(epochs)
    median_seconds = statistics.median(seconds)
    mean_seconds = statistics.mean(seconds)
    avg_epoch_seconds = statistics.mean(
        run["seconds"] / run["epochs"] for run in experiment_runs
    )

    print(
        f"| `{experiment}` "
        f"| {latent} "
        f"| {batch} "
        f"| {median_epochs:g} ({min(epochs)}–{max(epochs)}) "
        f"| {median_seconds:.1f} s "
        f"| {mean_seconds:.1f} s "
        f"| {avg_epoch_seconds:.3f} |"
    )
