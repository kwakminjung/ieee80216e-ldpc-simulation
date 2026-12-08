# Digital Communication Systems · IEEE 802.16e LDPC

This Python project implements the IEEE 802.16e LDPC codec for GIST's EC5204 Digital Communication Systems course, following `docs/Project Description-2026.pdf`. The encoder turns 288-bit information blocks into 576-bit codewords. Both missions simulate BPSK transmission over an AWGN channel and compare LDPC with sum-product decoding against uncoded BPSK at the same $E_b/N_0$.

## Setup

From the project root, create a virtual environment and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Mission 1 · Bit Error Rate and Coding Gain

The simulation transmits random bits and aims to collect at least 1,000 bit errors at each $E_b/N_0$ point to estimate the bit error rate (BER). The plot compares the LDPC results with both simulated and theoretical curves for uncoded BPSK. At a BER of $10^{-5}$, the measured coding gain is about 6.8 dB relative to the uncoded theory curve.

```bash
python mission1_ber.py
```

The full simulation takes about 10 minutes and saves `results/mission1_ber.csv` and `figures/mission1_ber.png`. If you already have the CSV, run `python mission1_ber.py --plot` to redraw the plot from the saved results.

![Mission 1 BER curves and coding gain](figures/mission1_ber.png)

## Mission 2 · Image Transmission and Recovery

The script converts an image to bits, simulates transmission, and compares the original image with the uncoded and LDPC-decoded images at 0 dB and 3 dB. In the example below, LDPC decoding recovered every image bit at 3 dB.

```bash
python mission2_image.py                   # Use the default image
python mission2_image.py path/to/photo.jpg  # Use your own image
```

The default input is `data/origin_img.jpg`. The demo takes about 15 seconds and saves the comparison to `figures/mission2_images.png`.

![Original, uncoded, and LDPC-decoded images at 0 dB and 3 dB](figures/mission2_images.png)
