"""Monte-Carlo BER of the LDPC-coded system at one Eb/N0 point (Mission 1, steps 2-7)."""

import numpy as np

from ldpc.channel.awgn_channel import awgn_channel
from ldpc.channel.bpsk_modulate import bpsk_modulate
from ldpc.channel.channel_llr import channel_llr
from ldpc.channel.noise_variance import noise_variance
from ldpc.encoder.ldpc_encode import ldpc_encode
from ldpc.decoder.sum_product_decode import sum_product_decode


def simulate_ldpc_ber(ebn0_db, H, z, min_bit_errors, rng, words_per_batch=2000,
                      max_words=2_000_000, max_iterations=50):
    """Send batches of LDPC codewords until at least min_bit_errors information-bit errors.

    Same loop as simulate_uncoded_ber() in Step 1, with the encoder and decoder
    filled in. Errors are counted on the information bits u only (x_hat[:, :k]).

    max_words is a safety stop; if it is reached the point has fewer than
    min_bit_errors errors and the result says so (enough = False).

    Returns
    -------
    dict with ber, bit_errors, bits, word_errors, words, mean_iterations, enough
    """
    m, n = H.shape
    k = n - m
    code_rate = k / n                                   # 1/2
    sigma2 = noise_variance(ebn0_db, code_rate)         # sigma^2 = 1 / (2 * Rc * Eb/N0)

    bit_errors = word_errors = words = 0
    iteration_sum = 0
    while bit_errors < min_bit_errors and words < max_words:
        u = rng.integers(0, 2, (words_per_batch, k))    # 2) random information blocks
        x = ldpc_encode(u, H, z)                        # 3) efficient encoding
        s = bpsk_modulate(x)                            # 4) BPSK
        y = awgn_channel(s, sigma2, rng)                # 5) AWGN
        q = channel_llr(y, sigma2)                      #    channel LLR 2y/sigma^2
        x_hat, iterations = sum_product_decode(q, H, max_iterations)   # 6) message passing
        wrong = x_hat[:, :k] != u                       # 7) compare information bits
        bit_errors += int(wrong.sum())
        word_errors += int(wrong.any(axis=1).sum())
        words += words_per_batch
        iteration_sum += int(iterations.sum())

    return {"ber": bit_errors / (words * k), "bit_errors": bit_errors, "bits": words * k,
            "word_errors": word_errors, "words": words,
            "mean_iterations": iteration_sum / words, "enough": bit_errors >= min_bit_errors}
