# Digital Communication Systems · IEEE 802.16e LDPC

This Python project implements the IEEE 802.16e LDPC codec for GIST's EC5204 Digital Communication Systems course, following `docs/Project Description-2026.pdf`. The encoder turns 288-bit information blocks into 576-bit codewords. Both missions simulate BPSK transmission over an AWGN channel and compare LDPC with sum-product decoding against uncoded BPSK at the same $E_b/N_0$.

![System block diagram and corresponding project modules](figures/project_structure.png)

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

The script converts an RGB image to bits and compares uncoded BPSK with LDPC over AWGN at 0 dB and 3 dB. Run it with your own image.

```bash
python mission2_image.py path/to/photo.jpg
```

You can also put your image at `data/origin.jpg` and run `python mission2_image.py`. The script saves the original, uncoded, and LDPC-decoded images side by side in `figures/mission2_images.png`. The default photo and comparison PNG are kept locally.

The local experiment used a 192 × 256 RGB image after resizing, for 1,179,648 image bits in 4,096 blocks of 288 bits. It took about 16 seconds.

| $E_b/N_0$ | Uncoded bit errors | Uncoded BER | LDPC bit errors | LDPC BER |
| --- | ---: | ---: | ---: | ---: |
| 0 dB | 92,851 | 7.87 × 10⁻² | 143,045 | 1.21 × 10⁻¹ |
| 3 dB | 27,081 | 2.30 × 10⁻² | **3** | **2.54 × 10⁻⁶** |

## Decoder Walkthrough

The [iterative message passing slides](docs/iterative_message_passing.pdf) show how the sum-product decoder exchanges messages on the Tanner graph, corrects a bit in a simulated codeword, and repeats until the whole word passes the parity checks or reaches 50 rounds. Run the following command to reproduce the slides and PNGs.

```bash
python -m steps.step4_decoder_figures
```
