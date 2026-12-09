"""Build the English decoder slides and reusable PNGs.

Run from the project root: python -m steps.step4_decoder_figures
"""

from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

from ldpc.channel.awgn_channel import awgn_channel
from ldpc.channel.bpsk_modulate import bpsk_modulate
from ldpc.channel.channel_llr import channel_llr
from ldpc.channel.hard_decision import hard_decision
from ldpc.channel.noise_variance import noise_variance
from ldpc.code.build_parity_check_matrix import build_parity_check_matrix
from ldpc.decoder.sum_product_decode import sum_product_decode
from ldpc.decoder.sum_product_reference import sum_product_reference
from ldpc.encoder.ldpc_encode import ldpc_encode


PAPER, WHITE, INK = "#f6f6f1", "#ffffff", "#15252b"
MUTED, BORDER = "#52656c", "#d9e1dd"
TEAL, TEAL_BG = "#006f61", "#e4f2ee"
ORANGE, ORANGE_BG = "#a3480b", "#fff0e1"
BLUE, BLUE_BG = "#285787", "#e8f0fa"
RED, RED_BG = "#9b3656", "#faebf0"

BIT, CHECK_A, CHECK_B = 381, 69, 93
SEED, EBN0_DB, BATCH_SIZE = 2026, 3.0, 30


def label(ax, x, y, value, size=15, color=INK, *, bold=False, align="left", mono=False):
    ax.text(
        x, y, value, fontsize=size, color=color, ha=align, va="center",
        fontweight="bold" if bold else "normal",
        fontfamily="DejaVu Sans Mono" if mono else "DejaVu Sans",
    )


def box(ax, x, y, w, h, fill=WHITE, edge=BORDER, radius=16):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill, edgecolor=edge, linewidth=1.1,
    ))


def arrow(ax, start, end, color=MUTED, *, shrink=0, dashed=False):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=15, color=color,
        linewidth=1.8, shrinkA=shrink, shrinkB=shrink,
        linestyle="--" if dashed else "-",
    ))


def node(ax, x, y, name, *, check=False, color=TEAL, fill=TEAL_BG):
    if check:
        box(ax, x - 31, y - 31, 62, 62, fill, color, radius=7)
    else:
        ax.add_patch(Circle((x, y), 31, facecolor=fill, edgecolor=color, linewidth=1.1))
    label(ax, x, y, name, 15, color, bold=True, align="center")


def slide(number, title, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1600), ylim=(0, 900))
    ax.set_axis_off()
    label(ax, 64, 851, "EC5204   /   IEEE 802.16e LDPC", 12, TEAL, bold=True)
    label(ax, 64, 786, title, 35, bold=True)
    label(ax, 66, 733, subtitle, 15, MUTED)
    ax.plot((64, 1536), (65, 65), color=BORDER, linewidth=1)
    label(ax, 64, 36, "SUM-PRODUCT DECODER   /   BPSK OVER AWGN", 10, MUTED, bold=True)
    label(ax, 1536, 36, f"{number:02d} / 03", 10, MUTED, bold=True, align="right")
    return fig, ax


def round_slide(H):
    checks, bits = H.shape
    edges = np.count_nonzero(H)
    fig, ax = slide(
        1, "How one round of sum-product works",
        f"Tanner graph   ·   {bits} variable (bit) nodes   ·   {checks} check nodes   ·   {edges:,} edges (one per 1 in H)",
    )
    box(ax, 64, 159, 724, 535)
    box(ax, 812, 159, 724, 535)
    box(ax, 64, 82, 1472, 56, BLUE_BG, BLUE_BG, radius=10)
    label(ax, 85, 110, "START", 11, BLUE, bold=True)
    label(ax, 163, 110,
          r"Copy the channel log-likelihood ratio $\lambda_v=2y_v/\sigma^2$ to each edge from bit $v$.",
          15, BLUE)

    label(ax, 94, 659, "CHECK → BIT", 12, ORANGE, bold=True)
    label(ax, 94, 614, "Enforce even parity", 23, bold=True)
    label(ax, 94, 574, "Check c combines the messages from its other bits.", 15, MUTED)
    for x in (180, 337, 495):
        arrow(ax, (x, 396), (424, 498), TEAL, shrink=30)
    arrow(ax, (424, 498), (670, 396), ORANGE, shrink=26)
    node(ax, 424, 498, r"$c$", check=True, color=ORANGE, fill=ORANGE_BG)
    for x, name in zip((180, 337, 495, 670), (r"$v_1$", r"$v_2$", r"$\cdots$", r"$v$")):
        node(ax, x, 396, name)
    label(ax, 166, 346, "incoming bit messages", 12, TEAL, bold=True)
    label(ax, 670, 346, "target", 12, ORANGE, bold=True, align="center")
    label(ax, 94, 284,
          r"$P=\prod_{j\in\mathcal{V}(c)\setminus\{v\}}\tanh(q_{j\to c}/2)$",
          20)
    label(ax, 94, 231, r"$r_{c\to v}=\log\!\left(\frac{1+P}{1-P}\right)$", 20)
    label(ax, 94, 183, "Sign gives parity advice. A weak input limits its strength.", 13, MUTED)

    label(ax, 842, 659, "BIT → CHECK", 12, TEAL, bold=True)
    label(ax, 842, 614, "Send fresh evidence", 23, bold=True)
    label(ax, 842, 574, "Bit v adds its channel LLR and the other checks' advice.", 15, MUTED)
    for x in (943, 1089):
        arrow(ax, (x, 396), (1176, 482), ORANGE, shrink=26)
    arrow(ax, (1176, 482), (1405, 396), TEAL, shrink=26)
    box(ax, 1260, 474, 223, 49, BLUE_BG, BLUE_BG, radius=8)
    label(ax, 1371, 499, r"channel $\lambda_v$", 14, BLUE, align="center")
    arrow(ax, (1260, 496), (1210, 488), BLUE)
    node(ax, 1176, 482, r"$v$")
    for x, name in zip((943, 1089, 1405), (r"$c_1$", r"$c_2$", r"$c$")):
        node(ax, x, 396, name, check=True, color=ORANGE, fill=ORANGE_BG)
    label(ax, 871, 346, "incoming check messages", 12, ORANGE, bold=True)
    label(ax, 1405, 346, "target", 12, TEAL, bold=True, align="center")
    label(ax, 842, 284, r"$L_v=\lambda_v+\sum_{d\in\mathcal{C}(v)}r_{d\to v}$", 20)
    label(ax, 1504, 284, "Decision LLR (APP)", 12, BLUE, align="right")
    label(ax, 842, 231, r"$q_{v\to c}^{\,\mathrm{next}}=L_v-r_{c\to v}$", 20)
    label(ax, 1504, 231, "Outgoing edge message", 12, TEAL, align="right")
    label(ax, 842, 183, "Decide with all local checks. Omit the target in feedback.", 13, MUTED)
    return fig


def walkthrough_slide(H, y, llr, first):
    neighbors = np.flatnonzero(H[CHECK_A])
    neighbors = neighbors[neighbors != BIT]
    product = np.prod(np.tanh(llr[neighbors] / 2))
    a, b = (first["r"][c, BIT] for c in (CHECK_A, CHECK_B))
    app = first["app"][BIT]
    feedback = first["q"][BIT, CHECK_A]
    fig, ax = slide(
        2, "How a weak bit flips",
        rf"One simulated codeword at $E_b/N_0={EBN0_DB:g}$ dB   ·   Round 1   ·   "
        rf"$v_{{{BIT}}}$ is a transmitted 0   ·   Zero-based indices",
    )
    box(ax, 64, 205, 724, 489)
    box(ax, 812, 205, 724, 489)
    label(ax, 94, 659, f"CHECK {CHECK_A}   /   SIX OTHER BITS", 12, ORANGE, bold=True)
    label(ax, 94, 614, "The other bits favor even parity", 20, bold=True)
    label(ax, 94, 575, "At round 1, the incoming messages are channel LLRs.", 14, MUTED)
    for index, v in enumerate(neighbors):
        x = 94 + index * 111
        value = llr[v]
        color, fill = (BLUE, BLUE_BG) if value > 0 else (RED, RED_BG)
        box(ax, x, 432, 101, 95, fill, fill, radius=8)
        label(ax, x + 50.5, 494, rf"$v_{{{v}}}$", 15, color, align="center")
        label(ax, x + 50.5, 458, f"{value:+.2f}", 15, color, bold=True, align="center")
    label(ax, 94, 366, rf"$P=\prod \tanh(q/2)={product:+.4f}$", 21)
    label(ax, 94, 309,
          rf"$r_{{{CHECK_A}\to {BIT}}}=\log\!\left(\frac{{1+P}}{{1-P}}\right)={a:+.3f}$",
          21, ORANGE)
    label(ax, 94, 247, f"Positive advice favors 0 at bit {BIT}.", 14, MUTED)

    label(ax, 842, 659, f"BIT {BIT}   /   TWO CONNECTED CHECKS", 12, TEAL, bold=True)
    label(ax, 842, 614, "Add the channel and both checks", 20, bold=True)
    for index, (name, value, color, fill) in enumerate((
        ("Channel", llr[BIT], BLUE, BLUE_BG),
        (f"Check {CHECK_A}", a, ORANGE, ORANGE_BG),
        (f"Check {CHECK_B}", b, ORANGE, ORANGE_BG),
    )):
        x = 842 + index * 222
        box(ax, x, 431, 198, 97, fill, fill, radius=8)
        label(ax, x + 99, 496, name, 13, color, bold=True, align="center")
        label(ax, x + 99, 457, f"{value:+.3f}", 20, color, align="center")
        arrow(ax, (x + 99, 428), (1172, 381), color, shrink=4)
    label(ax, 1172, 342, rf"$L_{{{BIT}}}={app:+.3f}$", 26, TEAL, bold=True, align="center")
    label(ax, 1172, 288, "Channel alone: 1    →    After round 1: 0",
          16, bold=True, align="center")
    label(ax, 1172, 247,
          rf"Channel sample $y_{{{BIT}}}={y[BIT]:+.3f}$ gave a weak preference for 1.",
          13, MUTED, align="center")

    box(ax, 64, 82, 1472, 103, TEAL_BG, TEAL_BG, radius=10)
    label(ax, 86, 151, f"FEEDBACK TO CHECK {CHECK_A}", 11, TEAL, bold=True)
    label(ax, 86, 111,
          rf"$q_{{{BIT}\to {CHECK_A}}}^{{\,\mathrm{{next}}}}"
          rf"=L_{{{BIT}}}-r_{{{CHECK_A}\to {BIT}}}=({app:+.3f})-({a:+.3f})={feedback:+.3f}$",
          18, TEAL)
    label(ax, 848, 120, "The reply leaves out Check 69’s own message.", 14, TEAL)
    return fig


def loop_slide(failed_checks, wrong_bits):
    fig, ax = slide(
        3, "Why the decoder keeps iterating",
        "A bit can flip in one round. The decoder checks the parity of the entire word.",
    )
    box(ax, 64, 477, 1472, 217)
    label(ax, 86, 664, "ONE ROUND OF THE DECODER", 11, TEAL, bold=True)
    flow = (
        (90, 245, "Update check LLRs", ORANGE, ORANGE_BG),
        (385, 218, "Compute APP", BLUE, BLUE_BG),
        (650, 202, r"0 if $L>0$, else 1", TEAL, TEAL_BG),
        (900, 238, "Compute syndrome", ORANGE, ORANGE_BG),
    )
    for x, w, name, color, fill in flow:
        box(ax, x, 559, w, 61, fill, fill, radius=9)
        label(ax, x + w / 2, 589, name, 14, color, bold=True, align="center")
    for (x, w, *_), (next_x, *_) in zip(flow, flow[1:]):
        arrow(ax, (x + w + 4, 590), (next_x - 5, 590))
    arrow(ax, (1143, 590), (1180, 590))
    box(ax, 1185, 530, 324, 109, TEAL_BG, TEAL_BG, radius=9)
    label(ax, 1204, 609, r"$s=0$ or round 50", 16, TEAL, bold=True)
    label(ax, 1204, 574, "Return current word.", 14, TEAL)
    label(ax, 1204, 545, "Missions take the first 288 bits.", 11, TEAL)
    ax.plot((1019, 1019, 212), (559, 523, 523), color=MUTED, linewidth=1.7)
    arrow(ax, (212, 523), (212, 555))
    label(ax, 616, 499, r"$s\ne 0$ and round $<50$   ·   Continue with $q^{\,\mathrm{next}}=L-r$",
          14, align="center")

    box(ax, 64, 89, 738, 366)
    label(ax, 86, 424, "SAME CODEWORD   /   UNSATISFIED CHECKS", 11, TEAL, bold=True)
    chart = fig.add_axes((0.086, 0.218, 0.381, 0.209), facecolor=WHITE)
    rounds = np.arange(len(failed_checks))
    chart.plot(rounds, failed_checks, "-o", color=ORANGE, linewidth=2.5, markersize=7)
    chart.scatter(rounds[-1], failed_checks[-1], color=TEAL, s=55, zorder=3)
    for t, value in enumerate(failed_checks):
        chart.annotate(str(value), (t, value), (0, 10), textcoords="offset points",
                       ha="center", fontsize=12, color=TEAL if value == 0 else ORANGE)
    chart.set(xlim=(-0.20, rounds[-1] + 0.20), ylim=(-8, max(failed_checks) + 20),
              xticks=rounds, yticks=(0, 50, 100))
    chart.set_xticks(rounds, ["Channel", *(f"Round {t}" for t in rounds[1:])])
    chart.tick_params(axis="both", labelsize=10, colors=MUTED, length=0, pad=7)
    chart.grid(axis="y", color=BORDER, linewidth=0.7)
    chart.set_axisbelow(True)
    for spine in chart.spines.values():
        spine.set_visible(False)
    label(ax, 86, 143,
          f"True bit errors in this run: {' → '.join(map(str, wrong_bits))}.",
          12, MUTED)
    label(ax, 86, 112, "The simulator knows the input bits. The decoder sees only the syndrome.",
          11, MUTED)

    box(ax, 826, 89, 710, 366)
    label(ax, 849, 423, "FROM THE PYTHON CODE", 11, TEAL, bold=True)
    label(ax, 849, 381, "build_tanner_graph.py", 13, bold=True, mono=True)
    label(ax, 849, 352, "Builds edge indices from the nonzero entries of H.", 13, MUTED)
    label(ax, 849, 311, "check_node_update.py", 13, bold=True, mono=True)
    label(ax, 849, 282, "Multiplies inputs left and right of each target. Clips P before log.", 13, MUTED)
    label(ax, 849, 241, "sum_product_decode.py", 13, bold=True, mono=True)
    label(ax, 849, 212, "Reuses APP to compute q and removes finished words from the batch.", 13, MUTED)
    ax.plot((849, 1511), (183, 183), color=BORDER, linewidth=1)
    label(ax, 849, 151, r"Syndrome: $s=H\hat{x}^{\,T}\ \mathrm{mod}\ 2$", 15)
    label(ax, 849, 115, "A zero syndrome certifies a valid codeword.", 12, MUTED)
    return fig


def main():
    plt.switch_backend("Agg")
    H, _, z = build_parity_check_matrix(576)
    rng = np.random.default_rng(SEED)
    u = rng.integers(0, 2, (BATCH_SIZE, H.shape[1] - H.shape[0]), dtype=np.int64)
    x = ldpc_encode(u, H, z)
    sigma2 = noise_variance(EBN0_DB, 0.5)
    y = awgn_channel(bpsk_modulate(x), sigma2, rng)
    llr = channel_llr(y, sigma2)
    decoded, iterations = sum_product_decode(llr, H)
    history = sum_product_reference(llr[0], H, int(iterations[0]))
    initial = hard_decision(llr[0])
    decisions = [initial, *(record["x_hat"] for record in history)]
    failed_checks = [int(np.count_nonzero(H @ word % 2)) for word in decisions]
    wrong_bits = [int(np.count_nonzero(word != x[0])) for word in decisions]
    if not np.array_equal(decisions[-1], decoded[0]):
        raise RuntimeError("The reference trace and project decoder disagree.")

    root = Path(__file__).resolve().parents[1]
    output = root / "figures" / "decoder"
    output.mkdir(parents=True, exist_ok=True)
    pdf_path = root / "docs" / "iterative_message_passing.pdf"
    with plt.rc_context({"pdf.fonttype": 42, "mathtext.fontset": "dejavusans"}):
        pages = (
            ("01_sum_product_round", round_slide(H)),
            ("02_llr_walkthrough", walkthrough_slide(H, y[0], llr[0], history[0])),
            ("03_decoder_loop", loop_slide(failed_checks, wrong_bits)),
        )
        with PdfPages(pdf_path, metadata={"Title": "Iterative Message Passing in the IEEE 802.16e LDPC Decoder"}) as pdf:
            for name, fig in pages:
                pdf.savefig(fig)
                fig.savefig(output / f"{name}.png", dpi=120)
                plt.close(fig)
    print(f"Saved {pdf_path} and three PNGs in {output}.")
    print(f"Word 0, seed {SEED}, batch of {BATCH_SIZE} at {EBN0_DB:g} dB")
    print(f"Unsatisfied checks: {failed_checks}; incorrect coded bits: {wrong_bits}")


if __name__ == "__main__":
    main()
