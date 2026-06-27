"""End-to-end SerDes link simulation orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channel import lossy_channel
from .equalizer import ctle, ffe
from .eye import EyeMetrics, build_eye_diagram, measure_eye
from .signal import nrz_encode, prbs_generator


@dataclass
class LinkConfig:
    """SerDes link simulation parameters.

    Defaults approximate a UCIe Advanced-package link:
    16 GT/s, 0.5 V low-swing, 2 mm CoWoS interposer channel.
    """

    data_rate_gbps: float = 16.0
    prbs_order: int = 7
    n_bits: int = 2**13
    samples_per_bit: int = 64
    amplitude_v: float = 0.5

    # Channel
    channel_loss_db: float = 4.0
    channel_length_mm: float = 2.0  # metadata for display

    # Noise and jitter
    noise_rms_mv: float = 5.0
    jitter_rms_fraction: float = 0.02  # fraction of UI

    # Equalization
    ffe_taps: list[float] = field(default_factory=lambda: [1.0])
    use_ctle: bool = False
    ctle_peak_gain_db: float = 6.0


@dataclass
class SimResult:
    """Container for simulation outputs."""

    tx_waveform: np.ndarray
    rx_waveform: np.ndarray
    eq_waveform: np.ndarray
    eye_hist: np.ndarray
    eye_x: np.ndarray
    eye_y: np.ndarray
    metrics: EyeMetrics
    config: LinkConfig


def simulate(config: LinkConfig) -> SimResult:
    """Run a full TX → Channel → RX → Eye simulation.

    Signal flow:
        PRBS → NRZ encode → FFE (optional) → Channel loss →
        Noise + Jitter → CTLE (optional) → Eye diagram + metrics
    """
    bits = prbs_generator(order=config.prbs_order, length=config.n_bits)

    tx = nrz_encode(
        bits,
        samples_per_bit=config.samples_per_bit,
        amplitude=config.amplitude_v,
    )

    if len(config.ffe_taps) > 1:
        tx = ffe(tx, config.ffe_taps, config.samples_per_bit)

    rx = lossy_channel(
        tx,
        data_rate_gbps=config.data_rate_gbps,
        samples_per_bit=config.samples_per_bit,
        loss_db_at_nyquist=config.channel_loss_db,
    )

    if config.noise_rms_mv > 0:
        rng = np.random.default_rng(42)
        rx = rx + rng.normal(0.0, config.noise_rms_mv / 1000.0, len(rx))

    eq = rx.copy()

    if config.jitter_rms_fraction > 0:
        rng = np.random.default_rng(123)
        n = len(eq)
        t = np.arange(n, dtype=np.float64)
        jitter_std = config.jitter_rms_fraction * config.samples_per_bit
        t_jittered = t + rng.normal(0.0, jitter_std, n)
        eq = np.interp(t, t_jittered, eq)

    if config.use_ctle:
        eq = ctle(
            eq,
            data_rate_gbps=config.data_rate_gbps,
            samples_per_bit=config.samples_per_bit,
            peak_gain_db=config.ctle_peak_gain_db,
        )

    hist, x_edges, y_edges = build_eye_diagram(
        eq, config.samples_per_bit, amplitude=config.amplitude_v,
    )

    metrics = measure_eye(
        eq, config.samples_per_bit, config.data_rate_gbps, config.amplitude_v,
    )

    return SimResult(
        tx_waveform=tx,
        rx_waveform=rx,
        eq_waveform=eq,
        eye_hist=hist,
        eye_x=x_edges,
        eye_y=y_edges,
        metrics=metrics,
        config=config,
    )
