"""Benchmarking: measures latency, throughput, and resource usage for each enhancement method.

Runs both classical and model-based pipelines over the same fixed set of test frames
for reproducible, comparable results.
"""

import csv
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from capture import load_test_frames
from enhance_classical import enhance as classical_enhance
from enhance_model import TFLiteEnhancer


def get_system_stats() -> dict:
    """Snapshot current CPU and memory usage."""
    process = psutil.Process()
    mem = process.memory_info()
    return {
        "cpu_percent": process.cpu_percent(interval=None),
        "rss_mb": mem.rss / (1024 * 1024),
        "vms_mb": mem.vms / (1024 * 1024),
    }


def benchmark_method(
    frames: list[np.ndarray],
    method_name: str,
    method_fn,
    warmup: int = 3,
) -> dict:
    """Benchmark a single enhancement method over a list of frames.

    Args:
        frames: List of test images.
        method_name: Label for results.
        method_fn: Callable(frame) -> enhanced_frame.
        warmup: Number of frames to run before timing starts.

    Returns:
        Dictionary with benchmark results.
    """
    latencies = []
    rss_before = psutil.Process().memory_info().rss / (1024 * 1024)

    # Prime CPU percentage measurement
    psutil.cpu_percent(interval=None)
    time.sleep(0.05)

    for i, frame in enumerate(frames):
        t0 = time.perf_counter()
        _ = method_fn(frame)
        t1 = time.perf_counter()

        if i >= warmup:
            latencies.append((t1 - t0) * 1000)  # ms

    rss_after = psutil.Process().memory_info().rss / (1024 * 1024)
    cpu_pct = psutil.cpu_percent(interval=None)

    if not latencies:
        latencies = [0.0]

    latencies_arr = np.array(latencies)
    avg_ms = float(np.mean(latencies_arr))
    p99_ms = float(np.percentile(latencies_arr, 99))
    throughput = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "method": method_name,
        "num_frames": len(latencies),
        "warmup": warmup,
        "avg_latency_ms": round(avg_ms, 3),
        "p99_latency_ms": round(p99_ms, 3),
        "min_latency_ms": round(float(np.min(latencies_arr)), 3),
        "max_latency_ms": round(float(np.max(latencies_arr)), 3),
        "throughput_fps": round(throughput, 2),
        "cpu_percent": round(cpu_pct, 2),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "delta_rss_mb": round(rss_after - rss_before, 2),
    }


def run_benchmark(
    data_dir: str = "data/sample_lowlight",
    model_path: str = "models/model.tflite",
    output_csv: str = "results/benchmark_results.csv",
    num_frames: int = 20,
    warmup: int = 3,
):
    """Run full benchmark comparing classical vs model-based enhancement."""
    frames = load_test_frames(data_dir, limit=num_frames)
    if not frames:
        print(f"No test images in {data_dir}. Skipping benchmark.")
        return

    print(f"Benchmarking on {len(frames)} frames (warmup={warmup})...\n")

    results = []

    # Benchmark CLAHE
    print("Running CLAHE benchmark...")
    results.append(
        benchmark_method(frames, "clahe", lambda f: classical_enhance(f, method="clahe"), warmup)
    )

    # Benchmark histogram equalization
    print("Running histogram equalization benchmark...")
    results.append(
        benchmark_method(frames, "hist_eq", lambda f: classical_enhance(f, method="hist_eq"), warmup)
    )

    # Benchmark gamma correction
    print("Running gamma correction benchmark...")
    results.append(
        benchmark_method(frames, "gamma", lambda f: classical_enhance(f, method="gamma"), warmup)
    )

    # Benchmark TFLite model if available
    model_file = Path(model_path)
    if model_file.exists():
        print("Running TFLite model benchmark...")
        model = TFLiteEnhancer(model_path)
        results.append(
            benchmark_method(frames, "tflite_model", model.enhance, warmup)
        )
    else:
        print(f"Model not found at {model_path} — skipping model benchmark.")

    # Write CSV
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(results[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Print comparison table
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)
    header = f"{'Method':<18} {'Avg (ms)':<12} {'P99 (ms)':<12} {'Throughput':<14} {'CPU %':<10} {'RSS Δ MB':<10}"
    print(header)
    print("-" * 80)
    for r in results:
        row = f"{r['method']:<18} {r['avg_latency_ms']:<12.3f} {r['p99_latency_ms']:<12.3f} {r['throughput_fps']:<14.2f} {r['cpu_percent']:<10.2f} {r['delta_rss_mb']:<10.2f}"
        print(row)
    print("=" * 80)

    print(f"\nResults saved to {out_path}")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark enhancement methods")
    parser.add_argument("--data-dir", default="data/sample_lowlight")
    parser.add_argument("--model-path", default="models/model.tflite")
    parser.add_argument("--output", default="results/benchmark_results.csv")
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    run_benchmark(
        data_dir=args.data_dir,
        model_path=args.model_path,
        output_csv=args.output,
        num_frames=args.num_frames,
        warmup=args.warmup,
    )
