"""Bit stream -> image (inverse of image_to_bits)."""

import numpy as np


def bits_to_image(bits, shape):
    """Group the bits in 8s (MSB first) back into pixel values and reshape.

    Bits after the last pixel (the zero padding of the last block) are ignored.

    Parameters
    ----------
    bits : 1-D 0/1 array with at least prod(shape) * 8 entries
    shape : shape of the image, e.g. (H, W, 3)

    Returns
    -------
    uint8 array of the given shape
    """
    num_bits = int(np.prod(shape)) * 8
    return np.packbits(np.asarray(bits[:num_bits], dtype=np.uint8)).reshape(shape)
