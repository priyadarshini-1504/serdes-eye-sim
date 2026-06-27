# SerDes Eye Diagram Simulator

A Python-based simulation tool for high-speed serial link analysis. Models the
complete TX → Channel → RX signal path and generates industry-standard eye
diagrams with measured metrics (eye height, eye width, jitter).

Built for engineers working on UCIe, PCIe, NVLink, and other high-speed
interconnects who need to prototype equalization strategies and visualize signal
integrity without lab hardware.

## Features

- **PRBS Pattern Generation** — PRBS-7/15/23/31 per ITU-T O.150
- **NRZ Signaling** — Configurable amplitude and rise time
- **Channel Model** — Frequency-dependent loss (skin-effect + dielectric) for
  advanced package interconnects
- **TX Equalization** — N-tap Feed-Forward Equalizer (FFE)
- **RX Equalization** — Continuous-Time Linear Equalizer (CTLE) with
  configurable peaking
- **Eye Diagram** — 2D density heatmap with automatic metric extraction
- **Measurements** — Eye height (mV), eye width (ps), RMS jitter (ps)
- **CLI** — Command-line interface for quick analysis

## Quick Start

```bash
pip install -e ".[dev]"

# Basic 16 GT/s simulation (UCIe Advanced package)
serdes-sim --data-rate 16 --loss 4 --amplitude 0.5

# 32 GT/s with equalization
serdes-sim --data-rate 32 --loss 12 --ffe -0.1,0.8,-0.1 --ctle

# Save output
serdes-sim --data-rate 16 --loss 6 --save eye_16g.png
```

## Python API

```python
from serdes_sim import LinkConfig, simulate, plot_eye

config = LinkConfig(
    data_rate_gbps=16.0,
    amplitude_v=0.5,        # UCIe low-swing mode
    channel_loss_db=4.0,     # 2mm CoWoS interposer
    ffe_taps=[-0.1, 0.8, -0.1],
)

result = simulate(config)
print(result.metrics)

plot_eye(result.eye_hist, result.eye_x, result.eye_y,
         data_rate_gbps=16.0, metrics=result.metrics)
```

## Architecture

```
TX (PRBS → NRZ → FFE) → Channel (freq-dependent loss) → RX (noise + jitter → CTLE) → Eye Diagram
```

| Module | Purpose |
|--------|---------|
| `signal.py` | PRBS generation, NRZ/PAM4 encoding |
| `channel.py` | Lossy channel model (skin-effect + dielectric) |
| `equalizer.py` | FFE, CTLE, DFE equalization |
| `eye.py` | Eye diagram construction and metric extraction |
| `link.py` | End-to-end simulation orchestration |
| `cli.py` | Command-line interface |

## Example Output

Run the example script to generate comparison plots:

```bash
python examples/basic_simulation.py
```

This produces:
1. UCIe Advanced package eye diagram (16 GT/s, 2mm CoWoS, 0.5V swing)
2. Side-by-side comparison of no EQ vs. FFE vs. FFE+CTLE at 32 GT/s

## Roadmap

- [ ] PAM4 signaling support
- [ ] S-parameter file import (Touchstone .s4p)
- [ ] Decision Feedback Equalizer (DFE) with LMS adaptation
- [ ] Bathtub curve BER estimation
- [ ] Jitter decomposition (Rj, Dj, Tj)
- [ ] Interactive GUI dashboard (PySide6)
- [ ] IBIS-AMI model interface

## References

- UCIe 1.1 Specification — Die-to-Die interconnect
- IEEE 802.3 Clause 93 — SerDes electrical interface
- Stauffer et al., *High Speed Serdes Devices and Applications* (Springer)
