"""Mission 2 -- send a photo over AWGN, uncoded vs LDPC-coded, at a low and a high Eb/N0.

Steps of the project description: read the image (8 bits per colour value), cut
the bits into blocks of k = 288 (zero padding for the last block), encode, BPSK,
AWGN, decode, rebuild the image, compare with the uncoded (received) image.
Saves figures/mission2_images.png.

Run:  .venv/bin/python mission2_image.py [image_path]     (default data/origin.jpg, about 15 s)
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from ldpc.channel.awgn_channel import awgn_channel
from ldpc.channel.bpsk_modulate import bpsk_modulate
from ldpc.channel.channel_llr import channel_llr
from ldpc.channel.hard_decision import hard_decision
from ldpc.channel.noise_variance import noise_variance
from ldpc.code.build_parity_check_matrix import build_parity_check_matrix
from ldpc.encoder.ldpc_encode import ldpc_encode
from ldpc.decoder.sum_product_decode import sum_product_decode
from ldpc.utils.bits_to_image import bits_to_image
from ldpc.utils.image_to_bits import image_to_bits

IMAGE_PATH = Path(__file__).parent / "data" / "origin.jpg"
MAX_SIDE = 256          # longest side in pixels after resizing -> keeps the run well under 1 minute
EBN0_DB = [0.0, 3.0]    # low: below the LDPC waterfall;  high: LDPC error-free, uncoded still 2 % wrong
WORDS_PER_CHUNK = 1000  # codewords decoded together (limits memory)


def load_image(path, max_side):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # phone photos store rotation in EXIF
    image.thumbnail((max_side, max_side))        # keeps the aspect ratio
    return np.array(image)


def send_uncoded(bits, ebn0_db, rng):
    sigma2 = noise_variance(ebn0_db, 1.0)        # Rc = 1
    return hard_decision(awgn_channel(bpsk_modulate(bits), sigma2, rng))


def send_ldpc(bits, ebn0_db, H, z, rng):
    m, n = H.shape
    k = n - m
    num_blocks = -(-bits.size // k)              # ceil: blocks of k information bits
    padded = np.zeros(num_blocks * k, dtype=np.uint8)
    padded[:bits.size] = bits                    # zero padding of the last block
    U = padded.reshape(num_blocks, k)
    sigma2 = noise_variance(ebn0_db, k / n)      # Rc = 1/2, same Eb/N0 as uncoded

    U_hat = np.empty_like(U)
    for start in range(0, num_blocks, WORDS_PER_CHUNK):
        u = U[start:start + WORDS_PER_CHUNK]
        x = ldpc_encode(u, H, z)                                  # 4) encoding
        y = awgn_channel(bpsk_modulate(x), sigma2, rng)           # 5) BPSK, 6) AWGN
        x_hat, _ = sum_product_decode(channel_llr(y, sigma2), H)  # 7) decoding
        U_hat[start:start + WORDS_PER_CHUNK] = x_hat[:, :k]       # information part
    return U_hat.reshape(-1)[:bits.size]         # drop the padding


def main():
    total_start = time.perf_counter()
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else IMAGE_PATH
    H, _, z = build_parity_check_matrix(576)
    k = H.shape[1] - H.shape[0]
    rng = np.random.default_rng(2026)

    image = load_image(path, MAX_SIDE)
    bits = image_to_bits(image)
    print(f"Image {path.name}: {image.shape[1]} x {image.shape[0]} pixels x 3 colours, "
          f"{bits.size:,} bits -> {-(-bits.size // k)} LDPC blocks of k = {k}")

    rows = []
    for ebn0 in EBN0_DB:
        start = time.perf_counter()
        bits_uncoded = send_uncoded(bits, ebn0, rng)
        bits_ldpc = send_ldpc(bits, ebn0, H, z, rng)
        ber_uncoded = np.mean(bits_uncoded != bits)
        ber_ldpc = np.mean(bits_ldpc != bits)
        print(f"Eb/N0 = {ebn0:.1f} dB: uncoded BER = {ber_uncoded:.2e}, LDPC BER = {ber_ldpc:.2e} "
              f"({int(np.count_nonzero(bits_ldpc != bits))} wrong bits)  [{time.perf_counter() - start:.1f} s]")
        rows.append((ebn0, bits_to_image(bits_uncoded, image.shape), ber_uncoded,
                     bits_to_image(bits_ldpc, image.shape), ber_ldpc))

    print(f"Total time: {time.perf_counter() - total_start:.1f} s")
    plot_images(image, rows)


def plot_images(image, rows):
    surface, ink = "#fcfcfb", "#0b0b0b"
    panel_width = 3.2 * image.shape[1] / image.shape[0] + 0.4   # image 3.2 in high + margin
    fig, axes = plt.subplots(len(rows), 3, figsize=(3 * panel_width, 4.2 * len(rows)), facecolor=surface)
    for row_axes, (ebn0, img_uncoded, ber_uncoded, img_ldpc, ber_ldpc) in zip(axes, rows):
        panels = [(image, "Original\n(sent)"),
                  (img_uncoded, f"Uncoded BPSK, {ebn0:g} dB\nBER = {ber_uncoded:.2e}"),
                  (img_ldpc, f"LDPC (576, 288), {ebn0:g} dB\nBER = {ber_ldpc:.2e}")]
        for ax, (img, title) in zip(row_axes, panels):
            ax.imshow(img)
            ax.set_title(title, color=ink, fontsize=11)
            ax.axis("off")
    fig.suptitle("Mission 2: image transmission over AWGN at equal $E_b/N_0$", color=ink, fontsize=13)
    fig.tight_layout()

    figure_path = Path(__file__).parent / "figures" / "mission2_images.png"
    figure_path.parent.mkdir(exist_ok=True)
    fig.savefig(figure_path, dpi=150, bbox_inches="tight")
    print(f"Saved figure: {figure_path}")
    plt.show()


if __name__ == "__main__":
    main()
