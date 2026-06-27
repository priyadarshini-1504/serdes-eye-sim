"""Eye diagram construction, metric extraction, and plotting."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class EyeMetrics:
    """Measured eye diagram quality metrics."""

    eye_height_mv: float
    eye_width_ps: float
    eye_height_ratio: float  # normalized to full amplitude swing
    eye_width_ratio: float  # normalized to UI
    jitter_rms_ps: float

    def __str__(self) -> str:
        return (
            f"Eye Height : {self.eye_height_mv:7.1f} mV  "
            f"({self.eye_height_ratio:.1%} of swing)\n"
            f"Eye Width  : {self.eye_width_ps:7.1f} ps  "
            f"({self.eye_width_ratio:.1%} of UI)\n"
            f"Jitter RMS : {self.jitter_rms_ps:7.1f} ps"
        )


def build_eye_diagram(
    waveform: np.ndarray,
    samples_per_bit: int,
    n_bins_x: int = 256,
    n_bins_y: int = 256,
    amplitude: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct eye diagram by folding waveform at UI boundaries.

    Overlays consecutive 2-UI windows and builds a 2D density histogram,
    mimicking the persistence display of a real-time oscilloscope.

    Returns:
        (histogram, x_edges, y_edges) — ready for pcolormesh plotting.
    """
    window = 2 * samples_per_bit
    n_windows = len(waveform) // window

    t_norm = np.linspace(0.0, 2.0, window, endpoint=False)

    folded_t = np.tile(t_norm, n_windows)
    folded_v = waveform[: n_windows * window]

    hist, x_edges, y_edges = np.histogram2d(
        folded_t,
        folded_v,
        bins=[n_bins_x, n_bins_y],
        range=[[0.0, 2.0], [-amplitude * 1.5, amplitude * 1.5]],
    )

    return hist, x_edges, y_edges


def measure_eye(
    waveform: np.ndarray,
    samples_per_bit: int,
    data_rate_gbps: float,
    amplitude: float = 0.5,
) -> EyeMetrics:
    """Extract eye height, eye width, and jitter from a waveform.

    Samples the waveform at the center of each UI, separates high/low
    distributions, and measures worst-case opening. Jitter is estimated
    from zero-crossing phase variance.
    """
    n_bits = len(waveform) // samples_per_bit
    sample_indices = (
        np.arange(n_bits) * samples_per_bit + samples_per_bit // 2
    )
    sample_indices = sample_indices[sample_indices < len(waveform)]
    samples = waveform[sample_indices]

    high_samples = samples[samples > 0]
    low_samples = samples[samples <= 0]

    ui_ps = 1e3 / data_rate_gbps

    if len(high_samples) == 0 or len(low_samples) == 0:
        return EyeMetrics(0.0, 0.0, 0.0, 0.0, 0.0)

    eye_height = float(np.min(high_samples) - np.max(low_samples))
    eye_height_mv = max(0.0, eye_height * 1000.0)

    # Zero-crossing jitter estimation
    jitter_rms_ui = 0.0
    crossings = np.where(np.diff(np.sign(waveform)))[0]
    if len(crossings) > 10:
        crossing_phases = (crossings / samples_per_bit) % 1.0
        jitter_rms_ui = float(np.std(crossing_phases))

    jitter_rms_ps = jitter_rms_ui * ui_ps

    eye_width_ui = max(0.0, 1.0 - 6.0 * jitter_rms_ui)
    eye_width_ps = eye_width_ui * ui_ps

    return EyeMetrics(
        eye_height_mv=eye_height_mv,
        eye_width_ps=eye_width_ps,
        eye_height_ratio=max(0.0, eye_height / (2.0 * amplitude)),
        eye_width_ratio=eye_width_ui,
        jitter_rms_ps=jitter_rms_ps,
    )


def plot_eye(
    hist: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    data_rate_gbps: float,
    metrics: EyeMetrics | None = None,
    title: str = "Eye Diagram",
    save_path: str | None = None,
) -> None:
    """Render eye diagram as a density heatmap.

    Uses log-scale color mapping for visibility across trace densities,
    similar to infinite-persistence mode on a sampling oscilloscope.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    ui_ps = 1e3 / data_rate_gbps
    x_ps = x_edges * ui_ps
    y_mv = y_edges * 1000.0

    ax.pcolormesh(x_ps, y_mv, np.log1p(hist.T), cmap="inferno", shading="auto")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Voltage (mV)")
    ax.set_title(title)
    ax.axhline(y=0, color="white", linewidth=0.3, alpha=0.3)
    ax.axvline(x=ui_ps, color="white", linewidth=0.3, alpha=0.3)

    if metrics:
        info = (
            f"Eye Height: {metrics.eye_height_mv:.0f} mV  |  "
            f"Eye Width: {metrics.eye_width_ps:.1f} ps  |  "
            f"Jitter: {metrics.jitter_rms_ps:.1f} ps RMS"
        )
        ax.text(
            0.5, -0.10, info,
            transform=ax.transAxes, ha="center", fontsize=9, color="gray",
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.show()
