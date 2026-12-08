"""Mission 1 -- BER of the IEEE 802.16e LDPC code (n = 576, rate 1/2) vs uncoded BPSK.

Simulates both systems with at least 1000 bit errors per point, saves the numbers
to results/mission1_ber.csv, measures the coding gain and draws
figures/mission1_ber.png (LDPC simulation, uncoded simulation, uncoded theory).

Run:          .venv/bin/python mission1_ber.py          (about 10 minutes)
Replot only:  .venv/bin/python mission1_ber.py --plot   (reads the saved CSV)
"""

import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ldpc.channel.bpsk_ber_theory import bpsk_ber_theory
from ldpc.code.build_parity_check_matrix import build_parity_check_matrix
from ldpc.utils.simulate_ldpc_ber import simulate_ldpc_ber
from ldpc.utils.simulate_uncoded_ber import simulate_uncoded_ber

LDPC_EBN0_DB = [0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]
UNCODED_EBN0_DB = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
MIN_BIT_ERRORS = 1000
TARGET_BERS = [1e-2, 1e-3, 1e-4, 1e-5]          # slide 21 measures the gain at Pb = 1e-2
RESULTS = Path(__file__).parent / "results" / "mission1_ber.csv"


def ebn0_at_ber(ebn0_db, ber, target):
    """Eb/N0 where a simulated curve crosses `target`, by linear interpolation of log10(BER).
    None if the curve never gets below the target."""
    for i in range(len(ber) - 1):
        if ber[i] >= target > ber[i + 1] > 0:
            a, b = np.log10(ber[i]), np.log10(ber[i + 1])
            return ebn0_db[i] + (np.log10(target) - a) / (b - a) * (ebn0_db[i + 1] - ebn0_db[i])
    return None


def ebn0_at_ber_theory(target):
    """Eb/N0 where Q(sqrt(2 Eb/N0)) = target (bisection; the theory curve is decreasing)."""
    low, high = -5.0, 20.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if bpsk_ber_theory(mid)[0] > target else (low, mid)
    return (low + high) / 2


def run_simulations():
    H, _, z = build_parity_check_matrix(576)
    rng = np.random.default_rng(2026)
    rows = []

    print(f"LDPC (n = 576, k = 288, rate 1/2, I_max = 50), at least {MIN_BIT_ERRORS} bit errors per point")
    print(" Eb/N0 |    BER    | bit errors | info bits sent | word errors | mean iter | time")
    for ebn0 in LDPC_EBN0_DB:
        start = time.perf_counter()
        r = simulate_ldpc_ber(ebn0, H, z, MIN_BIT_ERRORS, rng)
        print(f" {ebn0:5.2f} | {r['ber']:.3e} | {r['bit_errors']:10d} | {r['bits']:14,d} | "
              f"{r['word_errors']:11d} | {r['mean_iterations']:9.1f} | {time.perf_counter() - start:5.0f} s"
              + ("" if r["enough"] else "   <- fewer than 1000 errors (max_words reached)"), flush=True)
        rows.append(("ldpc", ebn0, r["ber"], r["bit_errors"], r["bits"]))

    print("\nUncoded BPSK")
    for ebn0 in UNCODED_EBN0_DB:
        ber, errors, bits = simulate_uncoded_ber(ebn0, MIN_BIT_ERRORS, rng)
        print(f" {ebn0:5.2f} | {ber:.3e} | {errors:10d} | {bits:14,d} | theory {bpsk_ber_theory(ebn0)[0]:.3e}", flush=True)
        rows.append(("uncoded", ebn0, ber, errors, bits))

    RESULTS.parent.mkdir(exist_ok=True)
    with open(RESULTS, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "ebn0_db", "ber", "bit_errors", "bits"])
        writer.writerows(rows)
    print(f"\nSaved numbers: {RESULTS}")


def load_results():
    curves = {"ldpc": ([], []), "uncoded": ([], [])}
    with open(RESULTS) as f:
        for row in csv.DictReader(f):
            curves[row["system"]][0].append(float(row["ebn0_db"]))
            curves[row["system"]][1].append(float(row["ber"]))
    return {name: (np.array(x), np.array(y)) for name, (x, y) in curves.items()}


def coding_gains(ldpc_ebn0, ldpc_ber):
    """[(target BER, Eb/N0 uncoded, Eb/N0 LDPC, gain in dB)] for the targets the LDPC curve reaches."""
    gains = []
    for target in TARGET_BERS:
        ldpc_db = ebn0_at_ber(ldpc_ebn0, ldpc_ber, target)
        if ldpc_db is not None:
            uncoded_db = ebn0_at_ber_theory(target)
            gains.append((target, uncoded_db, ldpc_db, uncoded_db - ldpc_db))
    return gains


def plot_ber(curves, gains):
    surface, ink, ink_secondary, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
    blue, orange = "#2a78d6", "#eb6834"           # blue = uncoded BPSK (as in Step 1), orange = LDPC

    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=surface)
    ax.set_facecolor(surface)
    fine = np.linspace(0, 10.5, 300)
    ax.semilogy(fine, bpsk_ber_theory(fine), "-", color=blue, linewidth=2,
                label="Uncoded BPSK, theory  $Q(\\sqrt{2E_b/N_0})$")
    ax.semilogy(*curves["uncoded"], "o", color=blue, markersize=8,
                markeredgecolor=surface, markeredgewidth=1.5, label="Uncoded BPSK, simulation")
    ax.semilogy(*curves["ldpc"], "-o", color=orange, linewidth=2, markersize=8,
                markeredgecolor=surface, markeredgewidth=1.5,
                label="LDPC (576, 288), sum-product, $I_{max}$ = 50, simulation")

    if gains:                                     # arrow at the lowest BER the LDPC curve reaches
        target, uncoded_db, ldpc_db, gain = gains[-1]
        ax.annotate("", xy=(ldpc_db, target), xytext=(uncoded_db, target),
                    arrowprops=dict(arrowstyle="<->", color=ink, linewidth=1.2))
        ax.text((ldpc_db + uncoded_db) / 2, target * 1.6, f"coding gain {gain:.1f} dB",
                ha="center", va="bottom", color=ink, fontsize=11)

    ax.set_xlim(-0.2, 10.5)
    ax.set_ylim(1e-6, 0.5)
    ax.set_xlabel("$E_b/N_0$ (dB)", color=ink_secondary)
    ax.set_ylabel("Bit error rate (information bits)", color=ink_secondary)
    ax.set_title("Mission 1: IEEE 802.16e LDPC, n = 576, rate 1/2, vs uncoded BPSK (AWGN)",
                 color=ink, loc="left", fontsize=11)
    ax.grid(True, which="major", color=grid, linewidth=0.8)
    ax.grid(True, which="minor", color=grid, linewidth=0.4)
    ax.tick_params(colors=ink_secondary, which="both")
    for spine in ax.spines.values():
        spine.set_color("#c3c2b7")
    ax.legend(frameon=False, labelcolor=ink, loc="upper right")   # empty corner: no curve, no arrow

    figure_path = Path(__file__).parent / "figures" / "mission1_ber.png"
    figure_path.parent.mkdir(exist_ok=True)
    fig.savefig(figure_path, dpi=170, bbox_inches="tight")
    print(f"Saved figure: {figure_path}")
    plt.show()


def main():
    if "--plot" not in sys.argv:
        run_simulations()
    curves = load_results()
    gains = coding_gains(*curves["ldpc"])
    print("\nCoding gain (uncoded from theory, LDPC from the simulated curve):")
    for target, uncoded_db, ldpc_db, gain in gains:
        print(f"  BER {target:.0e}: uncoded {uncoded_db:.2f} dB, LDPC {ldpc_db:.2f} dB -> gain {gain:.2f} dB")
    plot_ber(curves, gains)


if __name__ == "__main__":
    main()
