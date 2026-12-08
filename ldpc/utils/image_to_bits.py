"""Image -> bit stream (Mission 2, step 2)."""

import numpy as np


def image_to_bits(image):
    """Every 8-bit pixel value becomes 8 bits, most significant bit first.

    Example: pixel value 200 = 11001000 in binary -> bits 1,1,0,0,1,0,0,0.

    Parameters
    ----------
    image : uint8 array, any shape (H x W for gray, H x W x 3 for colour)

    Returns
    -------
    bits : 1-D uint8 array of length image.size * 8
    """
    return np.unpackbits(np.asarray(image, dtype=np.uint8).reshape(-1))
