"""Step 2 -- build the parity-check matrix H and look at it.

Prints the scaled 12 x 24 shift matrix, the sizes of H and of A..E, one parity
check written out as an equation, and saves a picture of H
(figures/step2_H_structure.png).

Run:  .venv/bin/python -m steps.step2_show_H
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so this file also runs as 'python <folder>/<file>.py'

from ldpc.code.build_parity_check_matrix import build_parity_check_matrix
from ldpc.code.split_parity_check_matrix import split_parity_check_matrix


def main():
    H, shifts, z = build_parity_check_matrix(n=576)
    m, n = H.shape
    k = n - m

    print(f"Expansion factor z = {z},  H is {m} x {n},  k = n - m = {k},  rate = k/n = {k / n}")
    print(f"\nScaled shift matrix for z = {z}  ('.' = -1 = zero block, numbers = right shift):")
    print("      " + "".join(f"{j:4d}" for j in range(shifts.shape[1])))
    for i, row in enumerate(shifts):
        print(f"  {i:2d}: " + "".join(f"{'.' if p < 0 else p:>4}" for p in row))

    num_ones = int(H.sum())
    print(f"\nOnes in H: {num_ones} of {m * n:,} entries ({100 * num_ones / (m * n):.2f} %)  -> 'low density'")
    print(f"Row weights (bits per check):    {sorted(set(H.sum(axis=1).tolist()))}")
    print(f"Column weights (checks per bit): {sorted(set(H.sum(axis=0).tolist()))}")

    row = 0
    bits_in_check = np.flatnonzero(H[row])
    print(f"\nRow {row} of H as an equation (mod 2):  "
          + " + ".join(f"x{b}" for b in bits_in_check) + " = 0")

    print("\nSub-matrices for the efficient encoder:")
    for name, block in zip("ABTCDE", split_parity_check_matrix(H, z)):
        print(f"  {name}: {block.shape[0]:3d} x {block.shape[1]:3d}")

    plot_H(H, z)


def plot_H(H, z):
    """Dot for every 1 in H, hairlines between z x z blocks, labels for A..E."""
    surface, ink, ink_secondary, grid, accent = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"
    m, n = H.shape
    k = n - m

    fig, ax = plt.subplots(figsize=(11, 6), facecolor=surface)
    ax.set_facecolor(surface)
    for edge in range(0, n + 1, z):                       # block grid: one cell = one z x z block
        ax.axvline(edge - 0.5, color=grid, linewidth=0.6, zorder=0)
    for edge in range(0, m + 1, z):
        ax.axhline(edge - 0.5, color=grid, linewidth=0.6, zorder=0)

    rows, cols = np.nonzero(H)
    ax.scatter(cols, rows, s=1.2, marker="s", color=ink, linewidths=0)

    ax.axvline(k - 0.5, color=accent, linewidth=1.5)       # | between A and B
    ax.axvline(k + z - 0.5, color=accent, linewidth=1.5)   # | between B and T
    ax.axhline(m - z - 0.5, color=accent, linewidth=1.5)   # - between top and bottom
    # Labels sit in empty (all-zero) blocks so they never hide a 1 of H.
    for text, x, y in [("A", 6.5 * z, 5.5 * z),        # block (5, 6) is a zero block
                       ("B", k + z / 2, 2.5 * z),      # block (2, 12)
                       ("T", k + z + (m - z) * 0.6, (m - z) * 0.25),   # above the dual diagonal
                       ("C", 6.5 * z, m - z / 2),      # block (11, 6)
                       ("D", k + z * 0.25, m - z * 0.2),               # corner below D's diagonal
                       ("E", k + z + (m - z) / 2, m - z / 2)]:         # block (11, 18)
        ax.text(x, y, text, color=ink, fontsize=13, ha="center", va="center")

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(m - 0.5, -0.5)                              # row 0 at the top, like a matrix
    ax.set_aspect("equal")
    ax.set_xticks(range(0, n + 1, 4 * z))
    ax.set_yticks(range(0, m + 1, 4 * z))
    ax.set_xlabel("column = code bit (0..287 information u, 288..311 p1, 312..575 p2)", color=ink_secondary)
    ax.set_ylabel("row = parity check", color=ink_secondary)
    ax.set_title(f"Step 2: H of the IEEE 802.16e rate-1/2 code, n = {n}, z = {z}  "
                 f"({int(H.sum())} ones, one grid cell = one {z}x{z} block)", color=ink, loc="left", fontsize=11)
    ax.tick_params(colors=ink_secondary)
    for spine in ax.spines.values():
        spine.set_color("#c3c2b7")

    figure_dir = Path(__file__).resolve().parents[1] / "figures"
    figure_dir.mkdir(exist_ok=True)
    figure_path = figure_dir / "step2_H_structure.png"
    fig.savefig(figure_path, dpi=170, bbox_inches="tight")
    print(f"\nSaved figure: {figure_path}")
    plt.show()


if __name__ == "__main__":
    main()
