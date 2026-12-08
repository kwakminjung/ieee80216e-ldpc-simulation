"""Demo: what the receiver actually sees -- the distribution of y = s + n.

For each Eb/N0 the figure shows the received values y when bit 0 (s = +1) and
bit 1 (s = -1) are sent. Each cloud is a Gaussian bell centred at +1 or -1 with
variance sigma^2. The decision threshold is y = 0. The shaded tails are bit errors:
y <= 0 although +1 was sent, or y > 0 although -1 was sent. Their area is the BER.

    higher Eb/N0 -> smaller sigma^2 -> narrower bells -> smaller tails -> lower BER

Run:  .venv/bin/python -m steps.demo_received_histogram
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.channel.awgn_channel import awgn_channel
from ldpc.channel.bpsk_ber_theory import bpsk_ber_theory
from ldpc.channel.bpsk_modulate import bpsk_modulate
from ldpc.channel.noise_variance import noise_variance


def gaussian_pdf(y, mean, sigma2):
    """Probability density of N(mean, sigma2) evaluated at y."""
    return np.exp(-(y - mean) ** 2 / (2.0 * sigma2)) / np.sqrt(2.0 * np.pi * sigma2)


def main():
    rng = np.random.default_rng(seed=2026)
    ebn0_db_list = [0, 8]
    num_symbols = 200_000                                  # samples per bit value for the histogram

    surface, ink, ink_secondary, grid, axis_gray = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
    color = {0: "#2a78d6", 1: "#eb6834"}                   # bit 0 (s = +1) blue, bit 1 (s = -1) orange
    label = {0: "bit 0 sent (s = +1)", 1: "bit 1 sent (s = -1)"}

    y_axis = np.linspace(-3, 3, 1201)
    bins = np.linspace(-3, 3, 121)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor=surface)

    for ax, ebn0_db in zip(axes, ebn0_db_list):
        sigma2 = noise_variance(ebn0_db, code_rate=1.0)    # uncoded: sigma^2 = 1 / (2 * Eb/N0)
        for bit in (0, 1):
            s = bpsk_modulate(np.full(num_symbols, bit))   # all +1 or all -1
            y = awgn_channel(s, sigma2, rng)               # received values
            mean = 1.0 - 2.0 * bit                         # centre of the bell: +1 or -1

            ax.hist(y, bins=bins, density=True, color=color[bit], alpha=0.15)        # simulated y
            pdf = gaussian_pdf(y_axis, mean, sigma2)
            ax.plot(y_axis, pdf, color=color[bit], linewidth=2, label=label[bit])     # theory
            wrong_side = (y_axis <= 0) if bit == 0 else (y_axis > 0)                 # error region
            ax.fill_between(y_axis, 0, pdf, where=wrong_side, color=color[bit], alpha=0.55,
                            linewidth=0, label="decision error (area = BER)" if bit == 0 else None)

        ax.axvline(0, color=axis_gray, linewidth=1)
        ax.text(0.05, 1.45, "threshold y = 0", color=ink_secondary, fontsize=9)
        ber = bpsk_ber_theory(ebn0_db)[0]
        ax.set_title(f"$E_b/N_0$ = {ebn0_db} dB:   $\\sigma^2$ = {sigma2:.3f},   BER = {ber:.1e}",
                     color=ink, loc="left", fontsize=11)
        ax.set_xlabel("received value y", color=ink_secondary)
        ax.set_facecolor(surface)
        ax.grid(True, color=grid, linewidth=0.8)
        ax.tick_params(colors=ink_secondary)
        for spine in ax.spines.values():
            spine.set_color(axis_gray)

    axes[0].set_ylabel("probability density", color=ink_secondary)
    axes[0].set_ylim(0, 1.6)
    axes[0].legend(frameon=False, labelcolor=ink, loc="upper left", fontsize=9)
    fig.tight_layout()

    figure_dir = Path(__file__).resolve().parents[1] / "figures"
    figure_dir.mkdir(exist_ok=True)
    figure_path = figure_dir / "received_histogram.png"
    fig.savefig(figure_path, dpi=150, bbox_inches="tight")
    print(f"Saved figure: {figure_path}")
    for ebn0_db in ebn0_db_list:
        print(f"Eb/N0 = {ebn0_db} dB -> sigma^2 = {noise_variance(ebn0_db, 1.0):.4f}, "
              f"sigma = {np.sqrt(noise_variance(ebn0_db, 1.0)):.3f}, BER = {bpsk_ber_theory(ebn0_db)[0]:.2e}")
    plt.show()


if __name__ == "__main__":
    main()
