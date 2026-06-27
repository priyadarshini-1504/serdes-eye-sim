"""Frequency-dependent lossy channel model.

Models combined skin-effect (sqrt-f) and dielectric (linear-f) insertion loss
typical of advanced-package interconnects (CoWoS interposer, organic substrate,
PCB trace). The user specifies total loss at Nyquist; the frequency shape
follows the skin/dielectric ratio.
"""

from __future__ import annotations

import numpy as np


def lossy_channel(
    signal: np.ndarray,
    data_rate_gbps: float,
    samples_per_bit: int,
    loss_db_at_nyquist: float = 10.0,
    skin_effect_ratio: float = 0.6,
) -> np.ndarray:
    """Apply frequency-dependent insertion loss to a time-domain waveform.

    Transfer function magnitude:
        |H(f)| = 10^(-IL(f) / 20)
    where
        IL(f) = loss_db_at_nyquist * [r * sqrt(f/fN) + (1-r) * (f/fN)]

    with r = skin_effect_ratio and fN = Nyquist frequency.

    At f = fN the total loss equals loss_db_at_nyquist exactly.

    Args:
        signal: Input time-domain waveform.
        data_rate_gbps: Data rate in GT/s.
        samples_per_bit: Samples per unit interval.
        loss_db_at_nyquist: Total insertion loss at Nyquist (dB).
        skin_effect_ratio: Fraction of loss from skin effect (0–1).
            Typical values: 0.6 for short pkg traces, 0.4 for PCB.
    """
    n = len(signal)
    sample_rate = data_rate_gbps * samples_per_bit  # Gsamp/s
    nyquist_ghz = data_rate_gbps / 2.0

    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    f_norm = np.abs(freqs) / nyquist_ghz
    f_norm[0] = 0.0

    r = skin_effect_ratio
    loss_profile = r * np.sqrt(f_norm) + (1.0 - r) * f_norm

    loss_db = loss_db_at_nyquist * loss_profile
    magnitude = np.power(10.0, -loss_db / 20.0)

    spectrum = np.fft.rfft(signal)
    spectrum *= magnitude

    return np.fft.irfft(spectrum, n=n)
