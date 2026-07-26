#!/usr/bin/env python3
"""
Updated multi-panel threshold-ablation plot.

Changes from previous version:
- AUC removed
- no grid
- no "bin1/bin2" wording in the figure
- row labels use variance-range descriptions
- x-axis uses an explicit score-threshold label

Usage:
    python plot_qc_metrics_all_in_one_v2.py
or:
    python plot_qc_metrics_all_in_one_v2.py --out_dir ./qc_metric_plots_v2
"""

    # python src/plot/app_figures/plot_qc_threshold_sweeps.py --out_dir ./temp/figures/fig_app0_plots/qc_threshold_sweep_plots



from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def build_data():
    # low-variance regime: 0.1 <= variance < 0.4
    # sweep score threshold k, while the mid-variance regime is fixed
    low_var_rows = [
        dict(score_k=2.5, SpikeF1=0.099774, SAcc=0.66306, PosAcc=0.059908, ADiff=0.61693, PDist=0.36649, MSE=1.7138, PeakMAE=2.1248),
        dict(score_k=3.0, SpikeF1=0.12959,  SAcc=0.78137, PosAcc=0.088007, ADiff=0.68462, PDist=0.36285, MSE=2.7701, PeakMAE=2.8456),
        dict(score_k=3.5, SpikeF1=0.14352,  SAcc=0.82466, PosAcc=0.11542,  ADiff=0.69210, PDist=0.33345, MSE=3.6317, PeakMAE=3.5194),
        dict(score_k=4.5, SpikeF1=0.10933,  SAcc=0.81173, PosAcc=0.10577,  ADiff=0.71758, PDist=0.33746, MSE=5.6184, PeakMAE=3.8292),
        dict(score_k=5.5, SpikeF1=0.10740,  SAcc=0.79292, PosAcc=0.11576,  ADiff=0.70806, PDist=0.32578, MSE=4.1459, PeakMAE=3.8411),
        dict(score_k=6.5, SpikeF1=0.099608, SAcc=0.81640, PosAcc=0.094535, ADiff=0.71348, PDist=0.33269, MSE=23.4970, PeakMAE=3.8520),
    ]

    # mid-variance regime: 0.4 <= variance < 1.2
    # sweep score threshold k, while the low-variance regime is fixed
    mid_var_rows = [
        dict(score_k=2.5, SpikeF1=0.052528, SAcc=0.43705, PosAcc=0.032904, ADiff=0.75444, PDist=0.36686, MSE=1.5260, PeakMAE=2.3922),
        dict(score_k=3.0, SpikeF1=0.089372, SAcc=0.70779, PosAcc=0.065462, ADiff=0.74332, PDist=0.35400, MSE=2.4598, PeakMAE=2.9348),
        dict(score_k=4.0, SpikeF1=0.11523,  SAcc=0.81891, PosAcc=0.14903,  ADiff=0.68519, PDist=0.29756, MSE=5.9260, PeakMAE=4.3915),
        dict(score_k=4.5, SpikeF1=0.10328,  SAcc=0.84627, PosAcc=0.12690,  ADiff=0.70731, PDist=0.29266, MSE=15.8740, PeakMAE=4.7584),
        dict(score_k=5.5, SpikeF1=0.083226, SAcc=0.75280, PosAcc=0.17215,  ADiff=0.68607, PDist=0.28898, MSE=6.1623, PeakMAE=4.8415),
    ]

    df_low = pd.DataFrame(low_var_rows).sort_values("score_k").reset_index(drop=True)
    df_mid = pd.DataFrame(mid_var_rows).sort_values("score_k").reset_index(drop=True)
    return df_low, df_mid


METRICS = [
    ("SpikeF1 ↑", "SpikeF1"),
    ("SAcc ↑", "SAcc"),
    ("PosAcc ↑", "PosAcc"),
    ("ADiff ↓", "ADiff"),
    ("PDist ↓", "PDist"),
    ("MSE ↓", "MSE"),
    ("PeakMAE ↓", "PeakMAE"),
]


def plot_row(axs, df, row_label, baseline_x):
    for j, (title, col) in enumerate(METRICS):
        ax = axs[j]
        ax.plot(df["score_k"], df[col], marker="o", linewidth=1.7)
        ax.axvline(baseline_x, linestyle="--", linewidth=1.0)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(r"score threshold $k$ on $peak/\sigma^2$", fontsize=9)

        if j == 0:
            ax.set_ylabel(row_label, fontsize=10, fontweight="bold")

        for x, y in zip(df["score_k"], df[col]):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7)

        ax.tick_params(labelsize=8)
        # intentionally no grid


def make_figure(df_low, df_mid, out_dir):
    fig, axs = plt.subplots(2, 7, figsize=(21, 7.5))

    plot_row(
        axs[0],
        df_low,
        row_label="low-variance regime\n0.1 ≤ variance < 0.4",
        baseline_x=4.5,
    )
    plot_row(
        axs[1],
        df_mid,
        row_label="mid-variance regime\n0.4 ≤ variance < 1.2",
        baseline_x=4.5,
    )

    fig.suptitle(
        "Threshold Ablations Across Variance Regimes",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    png_path = out_dir / "qc_threshold_metrics_multipanel_v2.png"
    pdf_path = out_dir / "qc_threshold_metrics_multipanel_v2.pdf"
    pdf_path = out_dir / "qc_threshold_metrics_multipanel_v2.svg"

    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="qc_metric_plots_v2")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_low, df_mid = build_data()
    df_low.to_csv(out_dir / "low_variance_threshold_sweep.csv", index=False)
    df_mid.to_csv(out_dir / "mid_variance_threshold_sweep.csv", index=False)

    png_path, pdf_path = make_figure(df_low, df_mid, out_dir)

    report = [
        "Updated figure version:",
        "- AUC removed",
        "- grid removed",
        "- no bin1/bin2 wording",
        "- row labels changed to variance regimes",
        "- x-axis changed to explicit score threshold label",
        "",
        f"PNG: {png_path}",
        f"PDF: {pdf_path}",
    ]
    (out_dir / "README_v2.txt").write_text("\n".join(report))

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {out_dir / 'low_variance_threshold_sweep.csv'}")
    print(f"Saved: {out_dir / 'mid_variance_threshold_sweep.csv'}")
    print(f"Saved: {out_dir / 'README_v2.txt'}")


if __name__ == "__main__":
    main()
