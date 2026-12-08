"""Conversion from Eb/N0 (in dB) to the noise variance sigma^2 of the AWGN channel."""


def noise_variance(ebn0_db, code_rate):
    """Noise variance per received symbol:  sigma^2 = 1 / (2 * Rc * Eb/N0).

    Derivation (BPSK symbols are +1/-1):
      * energy per symbol            Es = 1
      * one information bit is carried by 1/Rc symbols, so
        energy per information bit   Eb = Es / Rc = 1 / Rc
      * real-valued AWGN with power spectral density N0/2 has
        variance                     sigma^2 = N0 / 2
      Hence  Eb/N0 = (1/Rc) / (2*sigma^2)   <=>   sigma^2 = 1 / (2 * Rc * Eb/N0).

    Uncoded transmission is the special case Rc = 1.

    Parameters
    ----------
    ebn0_db : float
        Eb/N0 in decibels.
    code_rate : float
        Code rate Rc = k/n (1.0 for uncoded, 0.5 for the rate-1/2 LDPC code).

    Returns
    -------
    sigma2 : float
        Noise variance sigma^2.
    """
    ebn0_linear = 10.0 ** (ebn0_db / 10.0)        # dB -> linear ratio
    return 1.0 / (2.0 * code_rate * ebn0_linear)
