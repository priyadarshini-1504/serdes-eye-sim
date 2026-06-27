"""TX and RX equalization: FFE, CTLE, DFE.

Implements the three standard SerDes equalizer stages used in high-speed
links (UCIe, PCIe, NVLink). FFE and CTLE operate in the frequency domain
for speed; DFE uses sample-by-sample LMS adaptation.
"""

from __future__ import annotations

import numpy as np


def ffe(
    signal: np.ndarray,
    taps: list[float],
    samples_per_bit: int,
) -> np.ndarray:
    """Apply Feed-Forward Equalizer (TX pre-emphasis).

    FIR filter with taps spaced one UI apart. The main cursor is
    typically the largest tap; pre- and post-cursors cancel ISI
    introduced by the channel.

    Args:
        signal: Input waveform.
        taps: FIR tap weights (e.g. [-0.1, 0.8, -0.1] for 3-tap).
        samples_per_bit: Samples per UI (taps are spaced 1 UI apart).

    Example:
        3-tap FFE with mild pre/post emphasis::

            equalized = ffe(tx_waveform, [-0.1, 0.8, -0.1], 64)
    """
    fir = np.zeros(len(taps) * samples_per_bit)
    for i, weight in enumerate(taps):
        fir[i * samples_per_bit] = weight

    return np.convolve(signal, fir, mode="same")


def ctle(
    signal: np.ndarray,
    data_rate_gbps: float,
    samples_per_bit: int,
    dc_gain_db: float = -3.0,
    peak_freq_ghz: float | None = None,
    peak_gain_db: float = 6.0,
) -> np.ndarray:
    """Apply Continuous-Time Linear Equalizer (RX).

    Models a peaking amplifier that boosts high frequencies to compensate
    channel roll-off. Gain transitions smoothly from dc_gain_db at DC to
    peak_gain_db at peak_freq_ghz.

    Args:
        signal: Input waveform.
        data_rate_gbps: Data rate in GT/s.
        samples_per_bit: Samples per UI.
        dc_gain_db: Gain at DC (typically negative = attenuation).
        peak_freq_ghz: Peaking frequency. Defaults to Nyquist / 2.
        peak_gain_db: Gain at peaking frequency (dB).
    """
    n = len(signal)
    sample_rate = data_rate_gbps * samples_per_bit
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    if peak_freq_ghz is None:
        peak_freq_ghz = data_rate_gbps / 4.0

    dc_lin = np.power(10.0, dc_gain_db / 20.0)
    peak_lin = np.power(10.0, peak_gain_db / 20.0)

    f_norm = freqs / peak_freq_ghz
    gain = dc_lin + (peak_lin - dc_lin) * (f_norm**2 / (1.0 + f_norm**2))

    spectrum = np.fft.rfft(signal)
    spectrum *= gain

    return np.fft.irfft(spectrum, n=n)


def dfe(
    signal: np.ndarray,
    n_taps: int,
    samples_per_bit: int,
    amplitude: float = 0.5,
    mu: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Decision Feedback Equalizer with LMS adaptation.

    Non-linear equalizer that subtracts post-cursor ISI using
    previously decided symbols. Tap weights adapt via least-mean-squares.

    Args:
        signal: Input waveform.
        n_taps: Number of feedback taps.
        samples_per_bit: Samples per UI.
        amplitude: Expected symbol amplitude for slicer decisions.
        mu: LMS step size (convergence vs. stability tradeoff).

    Returns:
        (equalized_samples, final_tap_weights)
    """
    n_symbols = len(signal) // samples_per_bit
    sample_offset = samples_per_bit // 2

    taps = np.zeros(n_taps)
    decisions = np.zeros(n_symbols)
    eq_samples = np.zeros(n_symbols)

    for i in range(n_symbols):
        raw = signal[i * samples_per_bit + sample_offset]

        correction = 0.0
        if i >= n_taps:
            correction = np.dot(taps, decisions[i - n_taps : i][::-1])

        eq_samples[i] = raw - correction
        decisions[i] = amplitude if eq_samples[i] > 0 else -amplitude

        if i >= n_taps:
            error = eq_samples[i] - decisions[i]
            taps += 2.0 * mu * error * decisions[i - n_taps : i][::-1]

    return eq_samples, taps
