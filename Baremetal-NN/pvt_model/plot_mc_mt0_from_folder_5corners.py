#!/usr/bin/env python3

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_amem_samples(csv_path, start_row=4, end_row=103, start_col=65, end_col=129):
    """Read 100 rows x 64 columns from an AMEM CSV file."""
    samples = []

    with open(csv_path, newline="") as handle:
        reader = csv.reader(handle)
        for row_idx, row in enumerate(reader):
            if start_row <= row_idx <= end_row:
                if len(row) < end_col:
                    raise ValueError(
                        f"CSV row {row_idx} in {csv_path} has only {len(row)} columns; "
                        f"expected at least {end_col}."
                    )
                values = [float(v.strip()) for v in row[start_col:end_col]]
                if len(values) != 64:
                    raise ValueError(
                        f"Expected 64 sampled values from row {row_idx}, got {len(values)}"
                    )
                samples.append(values)

    if len(samples) != 100:
        raise ValueError(
            f"Expected 100 sampled rows from {csv_path}, got {len(samples)}"
        )

    return np.asarray(samples, dtype=float)


def plot_one_mt0(csv_path, save_path, title, n_mc=100):
    """Plot the mean and 3-sigma band for one AMEM CSV file."""
    data = read_amem_samples(csv_path)[:n_mc]

    ideal = np.arange(0.1, 0.45, 0.00555, dtype=float)
    #print(f"  ideal: {ideal}")
    y_mean = np.mean(data, axis=0)
    y_std = np.std(data, axis=0)
    avg_std = np.mean(y_std)
    print(f"  avg_std: {avg_std:.6f}")

    plt.figure(figsize=(8, 6))
    plt.errorbar(
        ideal,
        y_mean,
        yerr=3.0 * y_std,
        fmt="o",
        capsize=4,
        elinewidth=1,
        markersize=4,
        label="MC mean ± 3σ",
    )
    plt.plot(ideal, ideal, "--", linewidth=1.5, label="Ideal y=x")
    plt.xlabel("Ideal result")
    plt.ylabel("Output")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"  Saved: {save_path}")


def main():
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "amem_plots"
    output_dir.mkdir(exist_ok=True)

    corners = ["TT", "FF", "SS", "SF", "FS"]
    temps = ["25", "-20", "85"]
    vdds = ["1", "0.9", "1.1"]

    generated = 0
    skipped = 0

    for corner in corners:
        for temp in temps:
            for vdd in vdds:
                csv_name = f"AMEM_test.lis_{corner}_{temp}_{vdd}.mt0.csv"
                csv_path = script_dir / csv_name

                if not csv_path.is_file():
                    print(f"Skip: {csv_name}")
                    skipped += 1
                    continue

                save_path = output_dir / f"amem_{corner}_{temp}_{vdd}.png"
                title = f"AMEM MC: {corner} corner, T={temp}, VDD={vdd}"
                plot_one_mt0(csv_path, save_path, title)
                generated += 1

    print("=" * 60)
    print(f"Generated plots: {generated}")
    print(f"Skipped files : {skipped}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()