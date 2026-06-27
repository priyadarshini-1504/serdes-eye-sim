"""Tests for PRBS generation and NRZ encoding."""

import numpy as np
import pytest

from serdes_sim.signal import nrz_encode, prbs_generator


class TestPRBS:
    def test_prbs7_default_length(self):
        seq = prbs_generator(order=7)
        assert len(seq) == 127

    def test_prbs15_default_length(self):
        seq = prbs_generator(order=15)
        assert len(seq) == 32767

    def test_output_is_binary(self):
        seq = prbs_generator(order=7)
        assert set(seq).issubset({0, 1})

    def test_maximal_length_balance(self):
        seq = prbs_generator(order=7)
        ones_ratio = np.sum(seq) / len(seq)
        assert 0.45 < ones_ratio < 0.55

    def test_custom_length(self):
        seq = prbs_generator(order=7, length=1000)
        assert len(seq) == 1000

    def test_invalid_order_raises(self):
        with pytest.raises(ValueError, match="Unsupported PRBS order"):
            prbs_generator(order=5)

    def test_reproducibility(self):
        a = prbs_generator(order=7)
        b = prbs_generator(order=7)
        np.testing.assert_array_equal(a, b)


class TestNRZ:
    def test_output_length(self):
        bits = np.array([0, 1, 0, 1])
        waveform = nrz_encode(bits, samples_per_bit=64)
        assert len(waveform) == 4 * 64

    def test_amplitude_without_smoothing(self):
        bits = np.array([0, 1, 0, 1] * 10)
        waveform = nrz_encode(
            bits, samples_per_bit=64, amplitude=0.5, rise_time_fraction=0,
        )
        assert np.max(waveform) == pytest.approx(0.5, abs=0.01)
        assert np.min(waveform) == pytest.approx(-0.5, abs=0.01)

    def test_smoothing_reduces_peak(self):
        bits = np.array([0, 1] * 40)
        sharp = nrz_encode(bits, samples_per_bit=8, rise_time_fraction=0)
        smooth = nrz_encode(bits, samples_per_bit=8, rise_time_fraction=0.4)
        assert np.max(smooth) < np.max(sharp)
