"""PRBS pattern generation and NRZ/PAM4 signal encoding."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

# Feedback tap positions per ITU-T O.150
_PRBS_TAPS: dict[int, tuple[int, int]] = {
    7: (7, 6),
    15: (15, 14),
    23: (23, 18),
    31: (31, 28),
}


def prbs_generator(order: int = 7, length: int | None = None) -> np.ndarray:
    """Generate a Pseudo-Random Binary Sequence (PRBS).

    Implements a linear-feedback shift register with XOR feedback
    per ITU-T O.150. Supports PRBS-7, -15, -23, -31.

    Args:
        order: PRBS polynomial order (7, 15, 23, or 31).
        length: Output length. Defaults to one full period (2^order - 1).

    Returns:
        Binary ndarray of 0s and 1s.
    """
    if order not in _PRBS_TAPS:
        raise ValueError(
            f"Unsupported PRBS order {order}. Use one of {sorted(_PRBS_TAPS)}"
        )

    tap_a, tap_b = _PRBS_TAPS[order]
    n_bits = (2**order - 1) if length is None else length
    register = np.ones(order, dtype=np.int8)
    sequence = np.empty(n_bits, dtype=np.int8)

    for i in range(n_bits):
        sequence[i] = register[-1]
        feedback = register[tap_a - 1] ^ register[tap_b - 1]
        register = np.roll(register, 1)
        register[0] = feedback

    return sequence


def nrz_encode(
    bits: np.ndarray,
    samples_per_bit: int = 64,
    amplitude: float = 0.5,
    rise_time_fraction: float = 0.1,
) -> np.ndarray:
    """Encode binary sequence as NRZ waveform with finite rise/fall times.

    Maps 0 → -amplitude, 1 → +amplitude, then smooths transitions
    with a Gaussian filter whose width is set by rise_time_fraction.

    Args:
        bits: Binary sequence (0s and 1s).
        samples_per_bit: Oversampling ratio (samples per UI).
        amplitude: Peak signal swing in volts (e.g. 0.5 for UCIe low-swing).
        rise_time_fraction: 10-90% rise time as fraction of UI.
    """
    levels = (2.0 * bits.astype(np.float64) - 1.0) * amplitude
    waveform = np.repeat(levels, samples_per_bit)

    if rise_time_fraction > 0:
        sigma = rise_time_fraction * samples_per_bit / 2.355
        waveform = gaussian_filter1d(waveform, sigma)

    return waveform


def pam4_encode(
    bits: np.ndarray,
    samples_per_bit: int = 64,
    amplitude: float = 0.5,
    rise_time_fraction: float = 0.1,
) -> np.ndarray:
    """Encode binary sequence as PAM4 waveform.

    Pairs consecutive bits into 4-level symbols:
    00 → -3, 01 → -1, 10 → +1, 11 → +3 (normalized to amplitude).

    Args:
        bits: Binary sequence (length must be even).
        samples_per_bit: Oversampling ratio (samples per symbol).
        amplitude: Peak signal swing in volts.
        rise_time_fraction: 10-90% rise time as fraction of UI.
    """
    if len(bits) % 2 != 0:
        bits = bits[:-1]

    symbol_idx = bits[0::2] * 2 + bits[1::2]
    level_map = np.array([-3.0, -1.0, 1.0, 3.0])
    levels = level_map[symbol_idx] * (amplitude / 3.0)

    waveform = np.repeat(levels, samples_per_bit)

    if rise_time_fraction > 0:
        sigma = rise_time_fraction * samples_per_bit / 2.355
        waveform = gaussian_filter1d(waveform, sigma)

    return waveform
