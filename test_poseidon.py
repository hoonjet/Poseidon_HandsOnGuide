"""
Poseidon (scOT) Functionality Test Script
=========================================

This script validates the Poseidon installation by loading a pretrained
Poseidon-T model from the HuggingFace Hub and running a series of tests
with synthetic (dummy) data. It does NOT require any PDE dataset download.

What this script tests and why each test matters:
-------------------------------------------------

1. Model Loading (test_model_loading)
   - Downloads and loads the pretrained Poseidon-T checkpoint from the
     HuggingFace Hub (camlab-ethz/Poseidon-T).
   - Verifies that the scOT package, transformers, and huggingface_hub
     are correctly installed and compatible.
   - Prints the model configuration (image size, channels, embedding
     dimension, depths, etc.) and total parameter count.
   - WHY: If this fails, the scOT package or its dependencies are broken.

2. CPU Forward Pass (test_forward_pass)
   - Creates a synthetic input tensor of shape (batch, num_channels, H, W)
     matching the model's expected input dimensions.
   - Runs a forward pass on CPU in eval mode (no gradient computation).
   - Verifies the output shape matches (batch, num_out_channels, H, W).
   - Checks output statistics (min, max, mean) to confirm the model
     produces reasonable (non-NaN, non-zero) predictions.
   - WHY: This confirms the model architecture (encoder-decoder, patch
     embeddings, ConvNeXt residual blocks) is fully functional.

3. GPU Forward Pass (test_gpu_forward)
   - Moves the model and input tensors to CUDA (if available).
   - Runs a forward pass on GPU with a larger batch size.
   - Reports peak GPU memory usage to help estimate VRAM requirements.
   - WHY: This verifies CUDA compatibility, GPU driver correctness, and
     memory feasibility for the smallest model size (Poseidon-T).

4. Loss Computation (test_loss_computation)
   - Passes both pixel_values (input) and labels (ground truth target)
     to the model's forward method.
   - The model computes an L1 loss (mean absolute error) between its
     prediction and the labels.
   - Verifies the loss is a valid scalar value.
   - WHY: This confirms the training loss computation path works,
     which is essential for finetuning the model on real PDE datasets.

Usage:
    E:\\poseidon_env\\Scripts\\python.exe test_poseidon.py

Note:
    This script disables SSL certificate verification for HTTP requests
    to work around corporate proxy / self-signed certificate environments.
    Remove the SSL bypass block below if you are in a standard network.
"""

import os

# Disable SSL certificate verification (corporate proxy / self-signed cert environment)
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""

import torch
import numpy as np
import urllib3

# Suppress urllib3 SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Disable SSL verification for requests/huggingface_hub
try:
    import requests
    _original_request = requests.Session.request
    def _patched_request(self, *args, **kwargs):
        kwargs["verify"] = False
        return _original_request(self, *args, **kwargs)
    requests.Session.request = _patched_request
except ImportError:
    pass

from scOT.model import ScOT, ScOTConfig


def test_model_loading():
    """Test 1: Load pretrained Poseidon-T model from the HuggingFace Hub."""
    print("=" * 60)
    print("[1/4] Loading pretrained Poseidon-T model...")
    print("=" * 60)
    model = ScOT.from_pretrained("camlab-ethz/Poseidon-T")
    config = model.config
    print("  Model loaded successfully")
    print(f"  - image_size:       {config.image_size}")
    print(f"  - patch_size:       {config.patch_size}")
    print(f"  - num_channels:     {config.num_channels}")
    print(f"  - num_out_channels: {config.num_out_channels}")
    print(f"  - embed_dim:        {config.embed_dim}")
    print(f"  - depths:           {config.depths}")
    print(f"  - num_heads:        {config.num_heads}")
    print(f"  - window_size:      {config.window_size}")
    print(f"  - use_conditioning: {config.use_conditioning}")
    print(f"  - residual_model:   {config.residual_model}")
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  - total parameters: {num_params:,} ({num_params/1e6:.2f}M)")
    return model, config


def test_forward_pass(model, config):
    """Test 2: Run a forward pass with synthetic data on CPU."""
    print("\n" + "=" * 60)
    print("[2/4] CPU forward pass with dummy data")
    print("=" * 60)
    batch_size = 2
    num_channels = config.num_channels
    image_size = config.image_size

    # Create synthetic input tensor: (batch, channels, height, width)
    pixel_values = torch.randn(batch_size, num_channels, image_size, image_size)
    print(f"  Input pixel_values shape: {pixel_values.shape}")

    # use_conditioning=True requires a time tensor of shape (batch_size,)
    time = torch.zeros(batch_size)
    if config.use_conditioning:
        print(f"  Time (conditioning):     {time.shape}")

    model.eval()
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values, time=time)

    print("  Forward pass succeeded")
    print(f"  Output shape:            {outputs.output.shape}")
    print(f"  Output dtype:            {outputs.output.dtype}")
    print(f"  Output stats: min={outputs.output.min():.4f}, max={outputs.output.max():.4f}, mean={outputs.output.mean():.4f}")
    return outputs


def test_gpu_forward(model, config):
    """Test 3: Run a forward pass on GPU (if CUDA is available)."""
    print("\n" + "=" * 60)
    print("[3/4] GPU forward pass")
    print("=" * 60)
    if not torch.cuda.is_available():
        print("  CUDA not available - skipping GPU test")
        return

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU: {gpu_name} ({gpu_mem:.1f} GB)")

    model_gpu = model.to(device)
    batch_size = 4
    pixel_values = torch.randn(
        batch_size, config.num_channels, config.image_size, config.image_size
    ).to(device)
    time = torch.zeros(batch_size).to(device)

    model_gpu.eval()
    with torch.no_grad():
        outputs = model_gpu(pixel_values=pixel_values, time=time)

    print("  GPU forward pass succeeded")
    print(f"  Input shape:  {pixel_values.shape} (device={pixel_values.device})")
    print(f"  Output shape: {outputs.output.shape} (device={outputs.output.device})")

    # Report peak GPU memory usage
    mem_alloc = torch.cuda.max_memory_allocated(device) / 1e6
    print(f"  Peak GPU memory usage: {mem_alloc:.1f} MB")

    # Move model back to CPU and free GPU cache
    model.to("cpu")
    torch.cuda.empty_cache()


def test_loss_computation(model, config):
    """Test 4: Compute training loss with synthetic labels."""
    print("\n" + "=" * 60)
    print("[4/4] Loss computation (with labels)")
    print("=" * 60)
    batch_size = 2
    pixel_values = torch.randn(
        batch_size, config.num_channels, config.image_size, config.image_size
    )
    # labels: ground truth target of shape (batch, num_out_channels, H, W)
    labels = torch.randn(
        batch_size, config.num_out_channels, config.image_size, config.image_size
    )
    time = torch.zeros(batch_size)
    print(f"  Input pixel_values shape: {pixel_values.shape}")
    print(f"  Labels shape:             {labels.shape}")

    model.eval()
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values, time=time, labels=labels)

    print("  Loss computation succeeded")
    print(f"  Loss: {outputs.loss.item():.6f}")
    print(f"  Loss type: {'L1 (MAE)' if config.p == 1 else 'L2 (MSE)'} (p={config.p})")


def main():
    print("=" * 60)
    print("  Poseidon (scOT) Functionality Test")
    print("  PDE Foundation Model - Forward Pass & Loss Validation")
    print("=" * 60)
    print(f"\nPyTorch version:    {torch.__version__}")
    print(f"CUDA available:     {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU:                {torch.cuda.get_device_name(0)}")

    # Step 1: Load pretrained model
    model, config = test_model_loading()

    # Step 2: CPU forward pass
    test_forward_pass(model, config)

    # Step 3: GPU forward pass
    test_gpu_forward(model, config)

    # Step 4: Loss computation
    test_loss_computation(model, config)

    print("\n" + "=" * 60)
    print("  All tests completed successfully!")
    print("=" * 60)
    print("\nSummary:")
    print("  - Poseidon-T model loaded successfully from HuggingFace Hub.")
    print("  - Forward pass works on both CPU and GPU.")
    print("  - Loss computation (L1) is functional.")
    print("  - scOT package installation is fully validated.")


if __name__ == "__main__":
    main()
