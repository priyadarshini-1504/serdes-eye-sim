"""Integration tests for end-to-end link simulation."""

import numpy as np
import pytest

from serdes_sim.link import LinkConfig, simulate


class TestLinkSimulation:
    def test_basic_run_produces_positive_eye(self):
        config = LinkConfig(n_bits=1024, samples_per_bit=32)
        result = simulate(config)
        assert result.metrics.eye_height_mv > 0

    def test_higher_loss_reduces_eye_height(self):
        low = simulate(LinkConfig(channel_loss_db=3.0, n_bits=2048))
        high = simulate(LinkConfig(channel_loss_db=15.0, n_bits=2048))
        assert low.metrics.eye_height_mv > high.metrics.eye_height_mv

    def test_ctle_improves_lossy_eye(self):
        base = dict(channel_loss_db=8.0, n_bits=4096, noise_rms_mv=1.0,
                    jitter_rms_fraction=0.005)
        no_eq = simulate(LinkConfig(**base, use_ctle=False))
        with_ctle = simulate(LinkConfig(**base, use_ctle=True,
                                        ctle_peak_gain_db=8.0))
        assert with_ctle.metrics.eye_height_mv > no_eq.metrics.eye_height_mv

    def test_ffe_produces_valid_output(self):
        result = simulate(LinkConfig(
            channel_loss_db=6.0, n_bits=2048,
            ffe_taps=[-0.1, 0.8, -0.1],
        ))
        assert result.metrics.eye_height_mv >= 0
        assert not any(map(np.isnan, [
            result.metrics.eye_height_mv,
            result.metrics.eye_width_ps,
            result.metrics.jitter_rms_ps,
        ]))

    def test_result_arrays_are_populated(self):
        result = simulate(LinkConfig(n_bits=512, samples_per_bit=32))
        assert result.tx_waveform.size > 0
        assert result.rx_waveform.size > 0
        assert result.eye_hist.size > 0
