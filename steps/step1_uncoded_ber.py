"""Step 1 -- skeleton of the whole simulation: uncoded BPSK over the AWGN channel.

Pipeline (the block diagram of the project description, with the LDPC encoder and
decoder still missing):

    random bits u --> [encoder: none] --> BPSK --> AWGN --> [decoder: threshold] --> u_hat

Goal: the simulated bit error rate (BER) must match the theory Pb = Q(sqrt(2*Eb/N0)).
If it does, the modulator, the channel, the Eb/N0 -> sigma^2 conversion and the
error counting are correct, and later steps only replace the two bracketed blocks.

Run:  .venv/bin/python -m steps.step1_uncoded_ber
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.channel.bpsk_ber_theory import bpsk_ber_theory
from ldpc.channel.noise_variance import noise_variance
from ldpc.utils.simulate_uncoded_ber import simulate_uncoded_ber


def main():
    rng = np.random.default_rng(seed=2026)            # fixed seed -> identical numbers on every run
    ebn0_db_list = np.arange(0, 10)                   # 0, 1, ..., 9 dB
    min_bit_errors = 1000                             # project rule: 1000 bit errors per Eb/N0 point
    tolerance = 0.10                                  # accept |sim/theory - 1| < 10 %

    ber_theory = bpsk_ber_theory(ebn0_db_list)
    ber_sim = np.zeros(len(ebn0_db_list))

    print("Eb/N0 [dB]   sigma^2         bits   errors    BER (sim)   BER (theory)   sim/theory")
    for i, ebn0_db in enumerate(ebn0_db_list):
        ber_sim[i], num_bit_errors, num_bits = simulate_uncoded_ber(ebn0_db, min_bit_errors, rng)
        sigma2 = noise_variance(ebn0_db, code_rate=1.0)
        print(f"{ebn0_db:10d}   {sigma2:7.4f}  {num_bits:11d}  {num_bit_errors:7d}"
              f"   {ber_sim[i]:10.3e}   {ber_theory[i]:12.3e}   {ber_sim[i] / ber_theory[i]:10.3f}")

    # Verification: every simulated point must lie within the tolerance of the theory.
    # (With 1000 errors the statistical spread of the estimate is about 1/sqrt(1000) = 3 %.)
    worst_deviation = np.max(np.abs(ber_sim / ber_theory - 1.0))
    verdict = "PASS" if worst_deviation < tolerance else "FAIL"
    print(f"\nLargest deviation from theory: {100 * worst_deviation:.1f} %"
          f"  (tolerance {100 * tolerance:.0f} %)  ->  {verdict}")

    plot_ber(ebn0_db_list, ber_sim)


def plot_ber(ebn0_db_list, ber_sim):
    """BER versus Eb/N0 on a logarithmic y-axis: theory as a line, simulation as markers."""
    surface, ink, ink_secondary, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
    blue = "#2a78d6"                                  # one colour = one system (uncoded BPSK)

    ebn0_db_fine = np.linspace(ebn0_db_list[0], ebn0_db_list[-1], 200)   # smooth theory curve

    fig, ax = plt.subplots(figsize=(7, 5), facecolor=surface)
    ax.set_facecolor(surface)
    ax.semilogy(ebn0_db_fine, bpsk_ber_theory(ebn0_db_fine), "-", color=blue, linewidth=2,
                label="Uncoded BPSK, theory  $Q(\\sqrt{2E_b/N_0})$")
    ax.semilogy(ebn0_db_list, ber_sim, "o", color=blue, markersize=9,
                markeredgecolor=surface, markeredgewidth=1.5,
                label="Uncoded BPSK, simulation (1000 bit errors per point)")

    ax.set_xlabel("$E_b/N_0$ (dB)", color=ink_secondary)
    ax.set_ylabel("Bit error probability", color=ink_secondary)
    ax.set_title("Step 1: uncoded BPSK over AWGN", color=ink, loc="left")
    ax.grid(True, which="major", color=grid, linewidth=0.8)
    ax.grid(True, which="minor", color=grid, linewidth=0.4)
    ax.tick_params(colors=ink_secondary, which="both")
    for spine in ax.spines.values():
        spine.set_color("#c3c2b7")
    ax.legend(frameon=False, labelcolor=ink)

    figure_dir = Path(__file__).resolve().parents[1] / "figures"
    figure_dir.mkdir(exist_ok=True)
    figure_path = figure_dir / "step1_uncoded_ber.png"
    fig.savefig(figure_path, dpi=150, bbox_inches="tight")
    print(f"Saved figure: {figure_path}")
    plt.show()                                        # opens a window when a display is available


if __name__ == "__main__":
    main()
