"""Command-line interface for SerDes link simulation."""

from __future__ import annotations

import argparse

from .eye import plot_eye
from .link import LinkConfig, simulate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SerDes Link & Eye Diagram Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  serdes-sim --data-rate 16 --loss 4 --amplitude 0.5\n"
            "  serdes-sim --data-rate 32 --loss 12 --ffe -0.1,0.8,-0.1 --ctle\n"
            "  serdes-sim --data-rate 16 --loss 6 --save eye.png\n"
        ),
    )
    parser.add_argument(
        "--data-rate", type=float, default=16.0,
        help="Data rate in GT/s (default: 16)",
    )
    parser.add_argument(
        "--loss", type=float, default=6.0,
        help="Channel insertion loss at Nyquist in dB (default: 6)",
    )
    parser.add_argument(
        "--amplitude", type=float, default=0.5,
        help="TX swing in V (default: 0.5)",
    )
    parser.add_argument(
        "--noise", type=float, default=5.0,
        help="RX noise RMS in mV (default: 5)",
    )
    parser.add_argument(
        "--ffe", type=str, default=None,
        help="FFE taps, comma-separated (e.g. -0.1,0.8,-0.1)",
    )
    parser.add_argument(
        "--ctle", action="store_true",
        help="Enable RX CTLE equalization",
    )
    parser.add_argument(
        "--ctle-gain", type=float, default=6.0,
        help="CTLE peak gain in dB (default: 6)",
    )
    parser.add_argument(
        "--prbs", type=int, default=7, choices=[7, 15, 23, 31],
        help="PRBS pattern order (default: 7)",
    )
    parser.add_argument(
        "--bits", type=int, default=8192,
        help="Number of bits to simulate (default: 8192)",
    )
    parser.add_argument(
        "--save", type=str, default=None,
        help="Save eye diagram to file (e.g. eye.png)",
    )
    parser.add_argument(
        "--title", type=str, default=None,
        help="Custom plot title",
    )

    args = parser.parse_args()

    ffe_taps = [1.0]
    if args.ffe:
        ffe_taps = [float(x) for x in args.ffe.split(",")]

    config = LinkConfig(
        data_rate_gbps=args.data_rate,
        prbs_order=args.prbs,
        n_bits=args.bits,
        amplitude_v=args.amplitude,
        channel_loss_db=args.loss,
        noise_rms_mv=args.noise,
        ffe_taps=ffe_taps,
        use_ctle=args.ctle,
        ctle_peak_gain_db=args.ctle_gain,
    )

    print(f"Simulating {args.data_rate} GT/s link ...")
    print(f"  Channel : {args.loss} dB loss at Nyquist")
    print(f"  TX swing: {args.amplitude * 1000:.0f} mV")
    if len(ffe_taps) > 1:
        print(f"  FFE     : {ffe_taps}")
    if args.ctle:
        print(f"  CTLE    : {args.ctle_gain} dB peak gain")
    print()

    result = simulate(config)
    print(result.metrics)

    title = args.title or (
        f"Eye Diagram \u2014 {args.data_rate} GT/s, {args.loss} dB loss"
    )
    plot_eye(
        result.eye_hist, result.eye_x, result.eye_y,
        data_rate_gbps=args.data_rate,
        metrics=result.metrics,
        title=title,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
