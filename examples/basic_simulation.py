"""Basic SerDes link simulation examples.

Demonstrates:
1. UCIe Advanced package eye diagram (16 GT/s, 2mm CoWoS, 0.5V swing)
2. Side-by-side comparison of equalization strategies at 32 GT/s
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from serdes_sim import LinkConfig, simulate, plot_eye


def ucie_advanced_example() -> None:
    """Simulate a UCIe Advanced-package link at 16 GT/s."""
    config = LinkConfig(
        data_rate_gbps=16.0,
        amplitude_v=0.5,
        channel_loss_db=4.0,
        channel_length_mm=2.0,
        noise_rms_mv=3.0,
        n_bits=2**14,
    )

    result = simulate(config)
    print("UCIe Advanced Package (16 GT/s, 2mm CoWoS, 0.5V swing)")
    print(result.metrics)
    print()

    plot_eye(
        result.eye_hist, result.eye_x, result.eye_y,
        data_rate_gbps=16.0,
        metrics=result.metrics,
        title="UCIe Advanced \u2014 16 GT/s, 2mm CoWoS, 0.5V swing",
        save_path="eye_ucie_advanced.png",
    )


def equalization_comparison() -> None:
    """Compare No EQ vs. FFE vs. FFE+CTLE at 32 GT/s."""
    base = LinkConfig(
        data_rate_gbps=32.0,
        channel_loss_db=12.0,
        channel_length_mm=5.0,
        n_bits=2**13,
    )

    configs = [
        ("No EQ", replace(base, ffe_taps=[1.0])),
        ("3-tap FFE", replace(base, ffe_taps=[-0.1, 0.8, -0.1])),
        ("FFE + CTLE", replace(base, ffe_taps=[-0.1, 0.8, -0.1], use_ctle=True)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (label, cfg) in zip(axes, configs):
        result = simulate(cfg)
        ui_ps = 1e3 / cfg.data_rate_gbps
        x_ps = result.eye_x * ui_ps
        y_mv = result.eye_y * 1000.0

        ax.pcolormesh(
            x_ps, y_mv, np.log1p(result.eye_hist.T),
            cmap="inferno", shading="auto",
        )
        ax.set_title(
            f"{label}\n"
            f"EH={result.metrics.eye_height_mv:.0f} mV, "
            f"EW={result.metrics.eye_width_ps:.1f} ps"
        )
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel("Voltage (mV)")

    plt.suptitle(
        "32 GT/s \u2014 Effect of Equalization on Eye Opening", fontsize=14,
    )
    plt.tight_layout()
    plt.savefig("equalization_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved: equalization_comparison.png")
    plt.show()


if __name__ == "__main__":
    ucie_advanced_example()
    equalization_comparison()
