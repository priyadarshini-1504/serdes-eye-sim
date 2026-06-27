"""SerDes Link & Eye Diagram Simulator.

Software-based simulation for high-speed serial link analysis.
Supports NRZ signaling with configurable channel models, equalization
(FFE/CTLE), and eye diagram visualization with metric extraction.
"""

__version__ = "0.1.0"

from .link import LinkConfig, simulate, SimResult
from .eye import EyeMetrics, plot_eye

__all__ = ["LinkConfig", "simulate", "SimResult", "EyeMetrics", "plot_eye"]
