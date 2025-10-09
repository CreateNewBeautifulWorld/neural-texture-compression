"""
Training Module
Handles training of neural texture compression models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from pathlib import Path

from network import LatentTextureCompressor, quantize_model_int8, dequantize_int8
from data import TextureDataset, create_uv_grid, save_compressed_texture, save_texture
from config import NetworkConfig, TrainingConfig
from mipmap import MipmapSampler


def compute_psnr(pred, target):
    """Compute Peak Signal-to-Noise Ratio"""
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def train_texture_compression(
    image_path,
    output_path,
    network_config: NetworkConfig,
    training_config: TrainingConfig,
    hr_resolution=None,  # High-res latent grid (auto-calculated if None)
    lr_resolution=None,  # Low-res latent grid (auto-calculated if None)
    grid_size_scale=4,   # Grid resolution scale (2/4/8), following NV's gridSizeScale
    save_reconstructions=True,
    use_mipmap=False,    # Enable mipmap multi-resolution training (matching NV)
    num_mip_levels=None  # Number of mip levels (None = auto)
):
    """
    Train a neural texture compression model on a single texture.
    Updated to support NV-compatible HR/LR dual latent grid architecture.

    Args:
        image_path: Path to input texture image
        output_path: Path to save compressed model
        network_config: Network architecture configuration
        training_config: Training hyperparameters
        hr_resolution: High-res latent grid resolution (H, W)
        lr_resolution: Low-res latent grid resolution (H, W)
        save_reconstructions: If True, save reconstruction images during training
    """

    # Setup device (works on CPU/Mac without GPU)
    device = torch.device(training_config.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load texture data
    print(f"Loading texture from: {image_path}")
    dataset = TextureDataset(image_path, normalize=True)

    if len(dataset) == 0:
        raise ValueError("No valid images found!")

    # For simplicity, train on first image
    target_texture, img_path = dataset[0]
    target_texture = target_texture.unsqueeze(0).to(device)  # (1, H, W, C)

    H, W, C = target_texture.shape[1:]
    print(f"Texture resolution: {H}x{W}, channels: {C}")

    # Auto-calculate grid resolutions if not specified (following NV's gridSizeScale)
    if hr_resolution is None:
        hr_h = max(H // grid_size_scale, 4)  # Minimum 4×4
        hr_w = max(W // grid_size_scale, 4)
        hr_resolution = (hr_h, hr_w)
        print(f"Auto-calculated HR grid: {hr_resolution} (scale={grid_size_scale})")

    if lr_resolution is None:
        # LR grid is typically HR/4 or HR/8
        lr_h = max(hr_resolution[0] // 4, 2)  # Minimum 2×2
        lr_w = max(hr_resolution[1] // 4, 2)
        lr_resolution = (lr_h, lr_w)
        print(f"Auto-calculated LR grid: {lr_resolution} (HR/4)")

    # For NV presets, output_channels is fixed at 16
    # We need to handle multi-channel textures differently
    # If C != output_channels, we'll need to adapt
    if C != network_config.output_channels:
        print(f"Warning: Texture has {C} channels but network outputs {network_config.output_channels}")
        print(f"Adjusting network output to match texture channels: {C}")
        network_config.output_channels = C
        # Recalculate input_channels with new output (FIXED: 4× HR sampling + 16 PE)
        hr_sampled = network_config.hr_features * 4
        pe_dims = 16 if network_config.use_positional_encoding else 0
        network_config.input_channels = hr_sampled + network_config.lr_features + pe_dims

    # Create UV grid
    uv_grid = create_uv_grid(H, W, device=device)  # (1, H, W, 2)

    # Create model with HR/LR dual latent grids
    print(f"Creating model with config: {network_config}")
    print(f"HR latent resolution: {hr_resolution}, features: {network_config.hr_features}")
    print(f"LR latent resolution: {lr_resolution}, features: {network_config.lr_features}")
    print(f"Positional encoding: {network_config.use_positional_encoding}")

    model = LatentTextureCompressor(
        network_config,
        hr_resolution=hr_resolution,
        lr_resolution=lr_resolution,
        image_size=(H, W)
    ).to(device)

    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Compression info: {model.get_compression_info()}")

    # Setup optimizer with separate learning rates for MLP and Grids
    # Following NV: Grid LR is 20× higher than MLP LR
    # Reason: Grid has many parameters but sparse updates (bilinear sampling affects ~4 points)
    mlp_lr = training_config.learning_rate
    grid_lr = training_config.learning_rate * 20  # 20× higher for grids

    param_groups = [
        {'params': model.decoder.parameters(), 'lr': mlp_lr, 'name': 'MLP'},
        {'params': [model.hr_latents], 'lr': grid_lr, 'name': 'HR_Grid'},
    ]

    # Add LR grid if it exists
    if model.lr_latents is not None:
        param_groups.append({
            'params': [model.lr_latents],
            'lr': grid_lr,
            'name': 'LR_Grid'
        })

    if training_config.optimizer.lower() == 'adam':
        optimizer = optim.Adam(param_groups)
    elif training_config.optimizer.lower() == 'adamw':
        optimizer = optim.AdamW(param_groups)
    else:
        optimizer = optim.SGD(param_groups)

    print(f"\n{'='*60}")
    print(f"Optimizer Configuration")
    print(f"{'='*60}")
    print(f"MLP learning rate:    {mlp_lr}")
    print(f"Grid learning rate:   {grid_lr} (20× higher)")
    print(f"Optimizer: {training_config.optimizer.upper()}")
    for group in param_groups:
        num_params = sum(p.numel() for p in group['params'])
        print(f"  {group['name']:10s}: {num_params:,} params, lr={group['lr']}")
    print(f"{'='*60}\n")

    # Setup loss function
    if training_config.loss_function.lower() == 'mse':
        criterion = nn.MSELoss()
    elif training_config.loss_function.lower() == 'l1':
        criterion = nn.L1Loss()
    else:
        criterion = nn.MSELoss()

    # Learning rate scheduler - Cosine Annealing (matching NV approach)
    # Gradually reduces LR from initial value to ~0 following cosine curve
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=training_config.num_epochs,
        eta_min=1e-6  # Minimum LR (close to 0)
    )

    # Training loop
    print(f"\nStarting training for {training_config.num_epochs} epochs...")
    best_loss = float('inf')

    # Training visualization: Track loss and PSNR history
    loss_history = []
    psnr_history = []

    # Grid freezing strategy (matching NV approach)
    # Freeze grids in the last 2.5% of training to stabilize convergence
    freeze_start_epoch = int(training_config.num_epochs * 0.975)
    print(f"Grid freezing: Will freeze grids at epoch {freeze_start_epoch} (last 2.5%)")

    # Progressive quantization strategy (matching NV approach)
    # Quantize at 92.5%, then fine-tune for remaining 7.5% with Int8 weights
    quantize_epoch = int(training_config.num_epochs * 0.925)
    print(f"Progressive quantization: Will quantize at epoch {quantize_epoch} (92.5%)")
    quantized_model = None

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Batch size for pixel sampling (following NV's approach)
    # NV uses kPixelsPerBatch = 64 (meaning 64K pixels)
    batch_size = min(training_config.batch_size, H * W)

    # Gradient accumulation strategy
    # Simulate larger batch size (e.g., 64K) without increasing memory
    # NV uses 64K pixels per batch, we use 16K × 4 accumulation steps
    accumulation_steps = 4
    effective_batch_size = batch_size * accumulation_steps
    print(f"\n{'='*60}")
    print(f"Gradient Accumulation Strategy")
    print(f"{'='*60}")
    print(f"Physical batch size:  {batch_size:,} pixels")
    print(f"Accumulation steps:   {accumulation_steps}")
    print(f"Effective batch size: {effective_batch_size:,} pixels (matches NV's 64K)")
    print(f"{'='*60}\n")

    # Mipmap sampler (if enabled)
    mipmap_sampler = None
    if use_mipmap:
        print(f"\n{'='*60}")
        print(f"Mipmap Multi-Resolution Training (matching NV)")
        print(f"{'='*60}")
        mipmap_sampler = MipmapSampler(target_texture, num_levels=num_mip_levels)
        print(f"Mip levels: {mipmap_sampler.num_levels}")
        for i, mip in enumerate(mipmap_sampler.mips):
            print(f"  Level {i}: {mip.shape[1]}×{mip.shape[2]} (LOD={i})")
        print(f"{'='*60}\n")

    # Calculate training coverage
    coverage = training_config.get_coverage_estimate(W, H)
    nv_coverage = 1562  # NV's coverage for reference

    print(f"\n{'='*60}")
    print(f"Training Coverage Analysis")
    print(f"{'='*60}")
    print(f"Image size: {H}×{W} = {H*W:,} pixels")
    print(f"Batch size: {batch_size:,} pixels/step ({batch_size/(H*W)*100:.1f}% of image)")
    print(f"Total steps: {training_config.num_epochs:,}")
    print(f"Training coverage: {coverage:.1f}× (NV: {nv_coverage}×)")

    if coverage < 500:
        print(f"⚠️  WARNING: Coverage is low! Recommended: 1,000-1,500×")
        print(f"   Consider: batch_size={batch_size*2:,} or num_epochs={training_config.num_epochs*2:,}")
    elif coverage < 1000:
        print(f"⚠️  Coverage is moderate. Better quality with 1,000-1,500×")
    else:
        print(f"✓ Coverage is good (>1,000×)")
    print(f"{'='*60}\n")

    for epoch in range(training_config.num_epochs):
        # Progressive quantization: Quantize at 92.5%, then continue training with dequantized weights
        if epoch == quantize_epoch:
            print(f"\n{'='*60}")
            print(f"📊 Progressive Quantization at epoch {epoch} (92.5%)")
            print(f"   Quantizing model to Int8, then dequantizing for fine-tuning")
            print(f"{'='*60}\n")

            # Quantize and dequantize to simulate Int8 inference during training
            quantized_state, scales = quantize_model_int8(model)
            dequantized_weights = dequantize_int8(quantized_state, scales)

            # Load dequantized weights back into model
            model_state = model.state_dict()
            for name, param in dequantized_weights.items():
                if name in model_state:
                    model_state[name].copy_(param)

            print(f"✓ Model weights updated with quantized→dequantized values")
            print(f"   Continuing training to adapt to Int8 quantization error\n")

        # Grid freezing: Freeze grids in last 2.5% of training (NV strategy)
        if epoch == freeze_start_epoch:
            print(f"\n{'='*60}")
            print(f"🔒 Freezing latent grids at epoch {epoch} (last 2.5%)")
            print(f"   Only MLP decoder will be trained from now on")
            print(f"{'='*60}\n")
            model.hr_latents.requires_grad = False
            if model.lr_latents is not None:
                model.lr_latents.requires_grad = False

        model.train()

        # Gradient accumulation: Only zero grad every N steps
        if epoch % accumulation_steps == 0:
            optimizer.zero_grad()

        # ========== Random Pixel Sampling (NV-style) ==========
        # Randomly sample pixels instead of processing entire image
        # This dramatically reduces memory usage and speeds up training

        if use_mipmap and mipmap_sampler is not None:
            # Mipmap sampling: Random mip level selection (matching NV)
            uv_batch, lod_batch, target_batch, mip_level = mipmap_sampler.sample_batch(
                batch_size, device=device
            )
            # uv_batch: (batch_size, 2)
            # lod_batch: (batch_size, 1)
            # target_batch: (batch_size, C)

            uv_samples = uv_batch.unsqueeze(0)  # (1, batch_size, 2)
            target_samples = target_batch.unsqueeze(0)  # (1, batch_size, C)

            # Forward pass with LOD information
            reconstructed_samples = model(uv_samples, lod=lod_batch)  # (1, batch_size, C)

        else:
            # Single-resolution sampling (LOD=0)
            # Generate random pixel indices
            num_pixels = H * W
            pixel_indices = torch.randint(0, num_pixels, (batch_size,), device=device)

            # Convert to (y, x) coordinates
            y_coords = pixel_indices // W
            x_coords = pixel_indices % W

            # Compute UV coordinates for sampled pixels
            u = (x_coords.float() + 0.5) / W
            v = (y_coords.float() + 0.5) / H
            uv_samples = torch.stack([u, v], dim=-1).unsqueeze(0)  # (1, batch_size, 2)

            # Forward pass on sampled pixels only (LOD=0 by default)
            # Note: The bilinear sampling in latent grids will affect ~4 grid points per pixel
            # So even random sampling covers the entire grid over multiple batches
            reconstructed_samples = model(uv_samples)  # (1, batch_size, C)

            # Get target colors for sampled pixels
            target_samples = target_texture[0, y_coords, x_coords].unsqueeze(0)  # (1, batch_size, C)

        # Compute loss (only on sampled pixels)
        loss = criterion(reconstructed_samples, target_samples)

        # Gradient accumulation: Scale loss by accumulation steps
        scaled_loss = loss / accumulation_steps

        # Backward pass
        # Gradients will backpropagate through:
        # 1. MLP weights (all get updated)
        # 2. Latent grids (only ~4 points per sampled pixel get gradients due to bilinear sampling)
        scaled_loss.backward()

        # Gradient accumulation: Only step optimizer every N epochs
        if (epoch + 1) % accumulation_steps == 0:
            optimizer.step()
            # Update scheduler after optimizer step
            scheduler.step()

        # Compute PSNR on sampled pixels (fast approximation)
        with torch.no_grad():
            psnr = compute_psnr(reconstructed_samples, target_samples)

        # Record training history for visualization
        loss_history.append(loss.item())
        psnr_history.append(psnr.item())

        # Print progress
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{training_config.num_epochs}] "
                  f"Loss: {loss.item():.6f}, PSNR: {psnr:.2f} dB (sampled)")

        # Save reconstructions periodically (full image reconstruction for visualization)
        if save_reconstructions and (epoch + 1) % training_config.save_interval == 0:
            with torch.no_grad():
                # Reconstruct full image for visualization
                full_reconstruction = model(uv_grid)  # (1, H, W, C)
                save_path = output_dir / f"reconstruction_epoch_{epoch+1}.png"
                save_texture(full_reconstruction, save_path)

        # Save best model
        if loss.item() < best_loss:
            best_loss = loss.item()

    # Final reconstruction
    model.eval()
    with torch.no_grad():
        final_reconstruction = model(uv_grid)
        final_psnr = compute_psnr(final_reconstruction, target_texture)

    print(f"\nTraining completed!")
    print(f"Final Loss: {best_loss:.6f}, Final PSNR: {final_psnr:.2f} dB")

    # Save compressed texture
    metadata = {
        'source_image': str(img_path),
        'resolution': (H, W),
        'channels': C,
        'final_loss': best_loss,
        'final_psnr': final_psnr.item(),
        'training_epochs': training_config.num_epochs,
        'hr_resolution': hr_resolution,
        'lr_resolution': lr_resolution
    }

    save_compressed_texture(model, output_path, metadata)

    # Save final reconstruction
    if save_reconstructions:
        final_path = output_dir / "reconstruction_final.png"
        save_texture(final_reconstruction, final_path)

    # Save training visualization (loss and PSNR curves)
    if save_reconstructions and len(loss_history) > 0:
        try:
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

            # Loss curve
            ax1.plot(loss_history, linewidth=1)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Training Loss')
            ax1.grid(True, alpha=0.3)

            # PSNR curve
            ax2.plot(psnr_history, linewidth=1)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('PSNR (dB)')
            ax2.set_title('Training PSNR')
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            curve_path = output_dir / "training_curves.png"
            plt.savefig(curve_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved training curves to {curve_path}")
        except ImportError:
            print("Warning: matplotlib not installed, skipping training visualization")

    # Experiment: Quantize to int8 and compare
    print("\nExperimenting with int8 quantization...")
    quantized_state, scales = quantize_model_int8(model)

    # Save quantized version
    quantized_path = str(output_path).replace('.pth', '_int8.pth')
    torch.save({
        'quantized_state': quantized_state,
        'scales': scales,
        'config': network_config.__dict__,
        'hr_resolution': hr_resolution,
        'lr_resolution': lr_resolution,
        'metadata': metadata
    }, quantized_path)
    print(f"Saved int8 quantized model to {quantized_path}")

    print(f"\nCompression complete! Output saved to {output_path}")

    return model, final_psnr.item()