"""Main pipeline: capture -> enhance -> output.

Supports both classical and model-based enhancement, live camera or offline images.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from capture import CameraCapture, load_image, load_test_frames
from enhance_classical import enhance as classical_enhance
from enhance_model import TFLiteEnhancer


def run_live_pipeline(
    method: str = "clahe",
    model_path: str = "models/model.tflite",
    output_dir: str | None = None,
    display: bool = True,
):
    """Run the enhancement pipeline on a live camera feed.

    Args:
        method: 'clahe' | 'hist_eq' | 'gamma' | 'model'
        model_path: Path to the .tflite model (only used if method='model').
        output_dir: If set, save each enhanced frame to this directory.
        display: If True, show output in an OpenCV window (set False for headless).
    """
    cap = CameraCapture(resolution=(640, 480))
    cap.start()

    model = None
    if method == "model":
        model = TFLiteEnhancer(model_path)

    out_path = Path(output_dir) if output_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    frame_count = 0
    try:
        while True:
            t0 = time.perf_counter()
            frame = cap.grab_frame()

            if method == "model":
                enhanced = model.enhance(frame)
            else:
                enhanced = classical_enhance(frame, method=method)

            latency_ms = (time.perf_counter() - t0) * 1000

            # Side-by-side comparison: original on left, enhanced on right
            display_frame = np.hstack([frame, enhanced])
            # Overlay latency
            cv2.putText(
                display_frame,
                f"{latency_ms:.1f}ms | {1000/latency_ms:.1f} fps",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            if display:
                cv2.imshow("Low-Light Enhancement", display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
            else:
                print(
                    f"Frame {frame_count}: {latency_ms:.1f}ms ({1000/latency_ms:.1f} fps)"
                )

            if out_path:
                cv2.imwrite(str(out_path / f"frame_{frame_count:05d}.png"), enhanced)

            frame_count += 1

    except KeyboardInterrupt:
        pass
    finally:
        cap.stop()
        if display:
            cv2.destroyAllWindows()
        print(f"\nProcessed {frame_count} frames.")


def run_offline_pipeline(
    method: str = "clahe",
    model_path: str = "models/model.tflite",
    data_dir: str = "data/sample_lowlight",
    output_dir: str = "results",
):
    """Run enhancement on saved test images and write before/after pairs."""
    frames = load_test_frames(data_dir)
    if not frames:
        print(f"No test images found in {data_dir}. Add images there first.")
        return

    model = None
    if method == "model":
        model = TFLiteEnhancer(model_path)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for i, frame in enumerate(frames):
        if method == "model":
            enhanced = model.enhance(frame)
        else:
            enhanced = classical_enhance(frame, method=method)

        # Save original and enhanced side-by-side
        combined = np.hstack([frame, enhanced])
        cv2.imwrite(str(out_path / f"compare_{i:03d}.png"), combined)
        cv2.imwrite(str(out_path / f"enhanced_{i:03d}.png"), enhanced)
        print(f"Processed image {i + 1}/{len(frames)}")

    print(f"Results saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Low-Light Vision Pipeline")
    parser.add_argument(
        "--method",
        choices=["clahe", "hist_eq", "gamma", "model"],
        default="clahe",
        help="Enhancement method to use.",
    )
    parser.add_argument("--model-path", default="models/model.tflite")
    parser.add_argument("--data-dir", default="data/sample_lowlight")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run on saved images instead of live camera.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Headless mode — no OpenCV window (for saving frames or remote runs).",
    )
    args = parser.parse_args()

    if args.offline:
        run_offline_pipeline(
            method=args.method,
            model_path=args.model_path,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
        )
    else:
        run_live_pipeline(
            method=args.method,
            model_path=args.model_path,
            output_dir=args.output_dir,
            display=not args.no_display,
        )


if __name__ == "__main__":
    main()
