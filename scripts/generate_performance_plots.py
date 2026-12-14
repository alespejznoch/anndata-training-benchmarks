import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_performance_plots(timings, epoch, source_timestamp, combine_stages=False):

    if epoch is None:
        plot_timings = timings
        plot_timings.insert(0, "global_batch", np.arange(len(plot_timings)))
        x_column = "global_batch"
        x_label = "Batch across all epochs"
        run_label = "Whole run"
        file_label = "whole_run"
        plot_length_mult = 1
    else:
        plot_timings = timings.loc[timings["epoch"] == epoch].copy()
        x_column = "batch"
        x_label = f"Batch within epoch {epoch}"
        run_label = f"Epoch {epoch}"
        file_label = f"epoch_{epoch}"
        plot_length_mult = 0.4

    stages = {
        "load_s": "Loader",
        "prepare_s": "Batch preparation",
        "train_s": "SVI training",
    }
    if combine_stages:
        plot_timings["combined_s"] = plot_timings[list(stages)].sum(axis=1)
        stages = {"combined_s": "Combined stages"}
    else:
        stages = {
            column: title
            for column, title in stages.items()
            if column in plot_timings.columns
        }

    colors = {
        "load_s": "C0",
        "prepare_s": "C1",
        "train_s": "C2",
        "combined_s": "C0",
    }

    fig, axes = plt.subplots(
        nrows=len(stages),
        ncols=1,
        figsize=(1920*plot_length_mult, 360 * len(stages), "px"),
        dpi=100,
        sharex=True,
    )

    axes = np.atleast_1d(axes)

    for axis, (column, title) in zip(axes, stages.items()):
        color = colors[column]
        throughput = plot_timings["cells"] / plot_timings[column] / 1e6

        axis.plot(
            plot_timings[x_column],
            throughput,
            color=color,
            linewidth=0.7,
            alpha=0.35,
            label="Per batch",
        )

        rolling_median = throughput.rolling(
            window=15,
            center=True,
            min_periods=1,
        ).median()
        axis.plot(
            plot_timings[x_column],
            rolling_median,
            color=color,
            linewidth=2,
            label="15-batch rolling median",
        )

        axis.set_title(f"{title} - {run_label}")
        axis.set_ylabel("Million cells/s")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.2)
        axis.legend()

    axes[-1].set_xlabel(x_label)
    fig.tight_layout()

    output_dir = PROJECT_ROOT / Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{source_timestamp}_{file_label}.png"
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    print(f"Plots generated into {output_path}.")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to the CSV file.",
    )

    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Epoch to display.",
    )

    parser.add_argument(
        "--combine-stages",
        action="store_true",
        help="Calculate throughput from the sum of all.",
    )

    args = parser.parse_args()
    csv_path = args.csv_path.expanduser()
    epoch = args.epoch

    if not csv_path.is_file():
        parser.error(f"CSV file does not exist: {csv_path}")

    source_timestamp = csv_path.stem.split("_", 1)[0]

    content = pd.read_csv(csv_path)
    print(f"Loaded {len(content)} batch records from {csv_path}.")

    generate_performance_plots(content, epoch, source_timestamp, args.combine_stages)

if __name__ == "__main__":
    main()
