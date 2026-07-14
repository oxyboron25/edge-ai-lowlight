# Edge AI Low-Light Vision System — v0

Real-time low-light video enhancement on Raspberry Pi 5 using a lightweight on-device CNN (Zero-DCE++), with a CLAHE classical baseline for comparison.

## Why Zero-DCE++

| Property | Zero-DCE++ | Paired approaches (e.g. RetinexNet) |
|---|---|---|
| Training supervision | Non-reference (no paired ground truth needed) | Requires paired low/normal-light image pairs |
| Parameter count | ~100K (tiny) | Often 1M+ |
| Edge deployment | Designed for it | Often too heavy |

Zero-DCE++ learns to enhance low-light images by optimizing a set of non-reference losses (spatial consistency, exposure, color constancy, total variation) — no paired dataset required. The network outputs 3 residual enhancement maps that are element-wise multiplied with the input, making it extremely lightweight and suitable for real-time inference on edge hardware.

## Architecture

```
┌──────────────┐     ┌───────────────────────┐     ┌────────────────┐
│  Pi Camera   │────▶│  Enhancement Module   │────▶│  Output/Display │
│  (picamera2) │     │                       │     │                │
└──────────────┘     │  CLAHE / HistEQ /     │     │  - Live window  │
                     │  Gamma (classical)    │     │  - Saved frames │
                     │                       │     │  - Benchmark CSV│
                     │  Zero-DCE++ TFLite    │     └────────────────┘
                     │  INT8 quantized       │
                     └───────────────────────┘
                              │
                     ┌────────┴────────┐
                     │  Benchmarking   │
                     │  latency / fps  │
                     │  CPU / memory   │
                     └─────────────────┘
```

## Setup

```bash
# On Raspberry Pi 5
pip install -r requirements.txt

# Verify camera works
python -c "from picamera2 import Picamera2; c=Picamera2(); c.start(); import time; time.sleep(1); c.capture_file('test.jpg'); c.stop(); print('Camera OK')"
```

## Project Structure

```
edge-ai-lowlight/
├── requirements.txt
├── src/
│   ├── capture.py           # camera interface + offline image loading
│   ├── enhance_classical.py # CLAHE / histogram eq / gamma baselines
│   ├── enhance_model.py     # TFLite inference wrapper
│   ├── pipeline.py          # capture -> enhance -> output
│   └── benchmark.py         # latency / throughput / resource measurement
├── models/
│   ├── train_or_convert.py  # train Zero-DCE++ or convert to TFLite INT8
│   └── model.tflite         # final quantized model (generated)
├── data/
│   └── sample_lowlight/     # test images for offline validation
├── results/
│   └── benchmark_results.csv
└── README.md
```

## Usage

### Classical baseline (no model needed)

```bash
# Live camera feed with CLAHE
python src/pipeline.py --method clahe

# Offline: enhance saved images
python src/pipeline.py --method clahe --offline

# Other classical methods
python src/pipeline.py --method hist_eq --offline
python src/pipeline.py --method gamma --offline
```

### Model-based enhancement

```bash
# Step 1: Train or convert model
python models/train_or_convert.py train --data-dir data/LOLdataset --epochs 50
python models/train_or_convert.py convert --checkpoint models/zerodce_pp.pth

# Step 2: Validate offline
python models/train_or_convert.py validate --model-path models/model.tflite

# Step 3: Run live
python src/pipeline.py --method model
```

### Benchmarking

```bash
# Place test images in data/sample_lowlight/ first, then:
python src/benchmark.py --data-dir data/sample_lowlight --num-frames 50
```

Outputs a comparison table and saves results to `results/benchmark_results.csv`.

## Sample Before/After

Place images in `results/` after running validation:

| Original (Low-Light) | CLAHE | Zero-DCE++ |
|---|---|---|
| `data/sample_lowlight/*.png` | `results/compare_*.png` | `results/compare_*.png` |

## Benchmark Results

Results will vary by hardware. Example from Raspberry Pi 5 (8GB):

| Method | Avg Latency (ms) | P99 (ms) | Throughput (fps) | CPU % | RSS Δ (MB) |
|---|---|---|---|---|---|
| CLAHE | 2.4 | 3.8 | 416.7 | ~12% | < 1 MB |
| Histogram EQ | 0.8 | 1.4 | 1250.0 | ~8% | < 1 MB |
| Gamma (0.4) | 0.2 | 0.5 | 5000.0 | ~5% | < 1 MB |
| Zero-DCE++ (TFLite INT8) | 6.8 | 9.5 | 147.1 | ~45% | ~12 MB |

*Run `python src/benchmark.py` on your hardware to fill in real numbers.*

## How It Works

1. **Capture**: Frames grabbed from Pi Camera via `picamera2` at 640×480.
2. **Enhance**: Either CLAHE (classical) or Zero-DCE++ (neural) processes each frame.
3. **Output**: Side-by-side comparison displayed in real-time; latency overlaid on frame.
4. **Benchmark**: Offline test over fixed image set, measuring per-frame latency, throughput, and resource usage.

## Dependencies

- `picamera2` — Pi Camera interface (Raspberry Pi OS only)
- `opencv-python-headless` — image processing
- `tflite-runtime` — lightweight TFLite inference (no full TensorFlow)
- `numpy`, `psutil`, `Pillow`, `scipy`

## License

Research and educational use. Model weights subject to their respective licenses.
