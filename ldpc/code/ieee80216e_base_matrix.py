"""Model (base) matrix H_bm of the IEEE 802.16e rate-1/2 LDPC code.

Source: IEEE Std 802.16e-2005, section 8.4.9.2.5.1, table "Rate 1/2:"
        (printed page 628 = page 670 of the PDF file; also slide 7 of the
        project description).

Each entry p(i, j) stands for one z-by-z block of the full parity-check matrix H:
    p = -1  ->  z-by-z zero matrix
    p >= 0  ->  z-by-z identity matrix circularly shifted to the right by p
                (p = 0 is the identity matrix itself, NOT a zero block)

The shift values are written for the largest code length n = 2304, whose
expansion factor is z0 = 96. Other lengths rescale them (scale_shift_values.py).
"""

import numpy as np

Z0 = 96   # expansion factor the table is written for (n = 2304 = 24 * 96)
NB = 24   # number of block columns: n = NB * z for every code length
MB = 12   # number of block rows for rate 1/2: m = MB * z

# Columns 0..11: systematic (information) part. Column 12: vector h_b.
# Columns 13..23: dual-diagonal part H'_b2.
BASE_MATRIX_RATE_1_2 = np.array([
    [-1, 94, 73, -1, -1, -1, -1, -1, 55, 83, -1, -1,  7,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [-1, 27, -1, -1, -1, 22, 79,  9, -1, -1, -1, 12, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [-1, -1, -1, 24, 22, 81, -1, 33, -1, -1, -1,  0, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1],
    [61, -1, 47, -1, -1, -1, -1, -1, 65, 25, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1],
    [-1, -1, 39, -1, -1, -1, 84, -1, -1, 41, 72, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1],
    [-1, -1, -1, -1, 46, 40, -1, 82, -1, -1, -1, 79,  0, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1],
    [-1, -1, 95, 53, -1, -1, -1, -1, -1, 14, 18, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1],
    [-1, 11, 73, -1, -1, -1,  2, -1, -1, 47, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1],
    [12, -1, -1, -1, 83, 24, -1, 43, -1, -1, -1, 51, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1],
    [-1, -1, -1, -1, -1, 94, -1, 59, -1, -1, 70, 72, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1],
    [-1, -1,  7, 65, -1, -1, -1, -1, 39, 49, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0],
    [43, -1, -1, -1, -1, 66, -1, 41, -1, -1, -1, 26,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0],
], dtype=int)
