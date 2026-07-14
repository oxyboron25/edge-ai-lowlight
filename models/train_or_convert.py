#!/usr/bin/env python3
"""Train Zero-DCE/Zero-DCE++ or convert a pretrained checkpoint to TFLite + INT8.

This script supports two workflows:
  1. TRAIN: Train Zero-DCE++ from scratch on a low-light dataset (e.g. LOL dataset).
  2. CONVERT: Convert an existing PyTorch checkpoint to TFLite with INT8 quantization.

Usage:
    # Train (downloads LOL dataset if not present):
    python models/train_or_convert.py train --data-dir data/LOLdataset --epochs 50

    # Convert a pretrained PyTorch checkpoint:
    python models/train_or_convert.py convert --checkpoint models/zerodce_pp.pth --output models/model.tflite
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Zero-DCE++ model definition (minimal, self-contained, no external deps)
# ---------------------------------------------------------------------------

def _build_zerodce_pp_model():
    """Build a Zero-DCE++ style lightweight network in pure NumPy/OpenCV for inference.

    For training, we use a PyTorch model. This function is only used when we
    need a pure-Python fallback. The real model lives in PyTorch.

    Returns a callable that takes a float32 [0,1] RGB image and returns enhanced.
    """
    raise NotImplementedError(
        "Use the PyTorch training path or provide a pre-trained checkpoint."
    )


# ---------------------------------------------------------------------------
# PyTorch training path
# ---------------------------------------------------------------------------

class ZeroDCEPlusPlus:
    """Lightweight Zero-DCE++ network — a small CNN that learns to enhance
    low-light images without paired ground truth supervision.

    Architecture: 7 convolutional layers with ReLU, outputs 3 enhancement maps
    that are multiplied element-wise with the input image.
    """

    def __init__(self):
        import torch
        import torch.nn as nn

        self.nn = nn
        self.torch = torch

        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        """Forward pass: x is a [B,3,H,W] tensor in [0,1]."""
        nn = self.nn
        feature = self.layers(x)
        # Zero-DCE learns residual enhancement maps
        enhanced = x + feature * x
        return torch.clamp(enhanced, 0, 1)


class ZeroDCEPlusPlusModel:
    """Wrapper for training/inference with the Zero-DCE++ architecture."""

    def __init__(self):
        import torch
        import torch.nn as nn

        self.torch = torch
        self.nn = nn

        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        feature = self.layers(x)
        enhanced = x + feature * x
        return self.torch.clamp(enhanced, 0, 1)


# ---------------------------------------------------------------------------
# Non-reference loss functions (Zero-DCE doesn't need paired ground truth)
# ---------------------------------------------------------------------------

def spatial_consistency_loss(enhanced, original):
    """Encourage local spatial differences in the enhanced image to be
    consistent with the original."""
    torch = __import__("torch")
    # Simple gradient-based consistency
    enhanced_gray = enhanced.mean(dim=1, keepdim=True)
    original_gray = original.mean(dim=1, keepdim=True)

    kernel = torch.tensor([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=torch.float32).view(1, 1, 3, 3)
    device = enhanced.device
    kernel = kernel.to(device)

    loss_enh = torch.nn.functional.conv2d(enhanced_gray, kernel, padding=1).abs().mean()
    loss_orig = torch.nn.functional.conv2d(original_gray, kernel, padding=1).abs().mean()

    return (loss_enh - loss_orig).abs()


def exposure_loss(enhanced, mean_val=0.6):
    """Encourage the mean luminance of enhanced patches to be close to a target."""
    torch = __import__("torch")
    enhanced_gray = enhanced.mean(dim=1)
    patch_size = 16
    mean_lum = enhanced_gray.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    mean_lum = mean_lum.contiguous().view(mean_lum.size(0), mean_lum.size(1), -1).mean(dim=2)
    return ((mean_lum - mean_val) ** 2).mean()


def color_constancy_loss(enhanced):
    """Encourage uniform mean color channels to prevent color casts."""
    torch = __import__("torch")
    mean_rgb = enhanced.mean(dim=(2, 3))  # [B, 3]
    mr, mg, mb = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
    return ((mr - mg) ** 2 + (mr - mb) ** 2 + (mg - mb) ** 2).mean()


def total_variation_loss(enhanced):
    """Encourage spatial smoothness in the enhanced image."""
    torch = __import__("torch")
    return (
        torch.abs(enhanced[:, :, :, :-1] - enhanced[:, :, :, 1:]).mean()
        + torch.abs(enhanced[:, :, :-1, :] - enhanced[:, :, 1:, :]).mean()
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    """Train Zero-DCE++ on a low-light dataset without paired supervision."""
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset: load low-light images (unpaired is fine for Zero-DCE)
    class LowLightDataset(Dataset):
        def __init__(self, root_dir, img_size=256):
            self.root = Path(root_dir)
            self.img_size = img_size
            # Support common dataset layouts
            candidates = []
            for sub in ["low", "input", "train/low", "eval/low", ""]:
                d = self.root / sub if sub else self.root
                if d.exists():
                    candidates.extend(
                        list(d.glob("*.png")) + list(d.glob("*.jpg")) + list(d.glob("*.bmp"))
                    )
            self.images = sorted(candidates)
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ])
            print(f"Found {len(self.images)} low-light images in {root_dir}")

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img = cv2.imread(str(self.images[idx]))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return self.transform(img)

    dataset = LowLightDataset(args.data_dir, img_size=args.img_size)
    if len(dataset) == 0:
        print("ERROR: No images found. Check your --data-dir path.")
        print("Expected a directory containing .png/.jpg low-light images.")
        print("You can download the LOL dataset from: https://dl.fbaipublicfiles.com/retinexnet/LOLdataset.zip")
        return

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    model = ZeroDCEPlusPlusModel()
    model.layers = model.layers.to(device)

    optimizer = torch.optim.Adam(model.layers.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"Training Zero-DCE++ for {args.epochs} epochs on {device}...")
    for epoch in range(args.epochs):
        model.layers.train()
        total_loss = 0
        for batch in loader:
            batch = batch.to(device)

            enhanced = model.forward(batch)

            loss_s = spatial_consistency_loss(enhanced, batch)
            loss_e = exposure_loss(enhanced)
            loss_c = color_constancy_loss(enhanced)
            loss_tv = total_variation_loss(enhanced)

            loss = loss_s + 6 * loss_e + 1 * loss_c + 16 * loss_tv

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / max(len(loader), 1)
        print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {avg_loss:.4f}")

        # Save sample enhanced image every 10 epochs
        if (epoch + 1) % 10 == 0:
            model.layers.eval()
            with torch.no_grad():
                sample = dataset[0].unsqueeze(0).to(device)
                enhanced_sample = model.forward(sample)
                out_dir = Path("results/training_samples")
                out_dir.mkdir(parents=True, exist_ok=True)
                sample_img = (enhanced_sample[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                cv2.imwrite(str(out_dir / f"epoch_{epoch+1:03d}.png"), cv2.cvtColor(sample_img, cv2.COLOR_RGB2BGR))
                print(f"  Saved sample to {out_dir / f'epoch_{epoch+1:03d}.png'}")

    # Save checkpoint
    ckpt_path = Path(args.checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.layers.state_dict(), str(ckpt_path))
    print(f"Checkpoint saved to {ckpt_path}")
    return model


# ---------------------------------------------------------------------------
# PyTorch -> TFLite conversion with INT8 quantization
# ---------------------------------------------------------------------------

def convert_to_tflite(checkpoint_path: str, output_path: str, img_size: int = 256):
    """Convert a trained PyTorch Zero-DCE++ checkpoint to INT8-quantized TFLite.

    Strategy: export via ONNX -> TensorFlow SavedModel -> TFLite with INT8 calibration.
    """
    import torch
    from pathlib import Path

    print("Loading checkpoint...")
    model = ZeroDCEPlusPlusModel()
    model.layers.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.layers.eval()

    # Step 1: Export to ONNX
    print("Exporting to ONNX...")
    dummy_input = torch.randn(1, 3, img_size, img_size)
    onnx_path = Path(output_path).with_suffix(".onnx")
    torch.onnx.export(
        model.layers,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    print(f"ONNX exported to {onnx_path}")

    # Step 2: ONNX -> TensorFlow via onnx-tf
    print("Converting ONNX -> TensorFlow...")
    try:
        from onnx_tf.backend import prepare
        import onnx
    except ImportError:
        print("Install onnx-tf: pip install onnx-tf")
        print("Alternatively, use: pip install onnx2tf")
        raise

    onnx_model = onnx.load(str(onnx_path))
    tf_rep = prepare(onnx_model)
    tf_dir = Path(output_path).with_suffix("_tf")
    tf_dir.mkdir(parents=True, exist_ok=True)
    tf_rep.export_graph(str(tf_dir))
    print(f"TensorFlow SavedModel exported to {tf_dir}")

    # Step 3: SavedModel -> TFLite with INT8 quantization
    print("Converting to TFLite with INT8 quantization...")
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(str(tf_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # INT8 full quantization using representative dataset
    def representative_dataset():
        for _ in range(100):
            data = np.random.rand(1, img_size, img_size, 3).astype(np.float32)
            yield [data]

    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(tflite_model)

    size_kb = out.stat().st_size / 1024
    print(f"TFLite INT8 model saved to {out} ({size_kb:.1f} KB)")
    return str(out)


# ---------------------------------------------------------------------------
# Offline validation
# ---------------------------------------------------------------------------

def validate_offline(model_path: str, data_dir: str = "data/sample_lowlight", output_dir: str = "results"):
    """Run the converted TFLite model on sample images and save before/after."""
    from enhance_model import TFLiteEnhancer

    model = TFLiteEnhancer(model_path)
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted(f for f in data_path.iterdir() if f.suffix.lower() in exts) if data_path.exists() else []

    if not files:
        print(f"No images in {data_dir}. Add test images there first.")
        return

    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            continue
        enhanced = model.enhance(img)
        combined = np.hstack([img, enhanced])
        cv2.imwrite(str(out_path / f"validation_{i:03d}.png"), combined)
        print(f"Validated: {f.name}")

    print(f"Validation results saved to {out_path}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train or convert Zero-DCE++ model")
    sub = parser.add_subparsers(dest="command")

    # Train subcommand
    train_p = sub.add_parser("train", help="Train Zero-DCE++ from scratch")
    train_p.add_argument("--data-dir", default="data/LOLdataset", help="Path to low-light dataset")
    train_p.add_argument("--epochs", type=int, default=50)
    train_p.add_argument("--batch-size", type=int, default=8)
    train_p.add_argument("--lr", type=float, default=1e-3)
    train_p.add_argument("--img-size", type=int, default=256)
    train_p.add_argument("--checkpoint-out", default="models/zerodce_pp.pth")

    # Convert subcommand
    conv_p = sub.add_parser("convert", help="Convert PyTorch checkpoint to TFLite INT8")
    conv_p.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    conv_p.add_argument("--output", default="models/model.tflite")
    conv_p.add_argument("--img-size", type=int, default=256)

    # Validate subcommand
    val_p = sub.add_parser("validate", help="Run converted model on sample images")
    val_p.add_argument("--model-path", default="models/model.tflite")
    val_p.add_argument("--data-dir", default="data/sample_lowlight")
    val_p.add_argument("--output-dir", default="results")

    args = parser.parse_args()

    if args.command == "train":
        model = train(args)
        if model is not None:
            print("\nTraining complete. Now convert to TFLite:")
            print(f"  python models/train_or_convert.py convert --checkpoint {args.checkpoint_out}")
    elif args.command == "convert":
        convert_to_tflite(args.checkpoint, args.output, args.img_size)
    elif args.command == "validate":
        validate_offline(args.model_path, args.data_dir, args.output_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
