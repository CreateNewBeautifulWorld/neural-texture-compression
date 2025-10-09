"""
Data Loading and Image Processing
Handles loading textures and preparing training data
"""

import os
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class TextureDataset(Dataset):
    """
    Dataset for loading texture images.
    Skips JPG files as requested.
    """

    def __init__(self, image_paths, target_size=None, normalize=True):
        """
        Args:
            image_paths: List of paths to texture images or single path
            target_size: Optional (H, W) to resize images
            normalize: If True, normalize pixel values to [0, 1]
        """
        if isinstance(image_paths, (str, Path)):
            image_paths = [image_paths]

        self.image_paths = self._filter_valid_images(image_paths)
        self.target_size = target_size
        self.normalize = normalize

        if len(self.image_paths) == 0:
            raise ValueError("No valid image files found!")

    def _filter_valid_images(self, paths):
        """Filter valid image files"""
        valid_extensions = {'.png', '.jpg', '.jpeg', '.tga', '.tiff', '.tif', '.bmp', '.exr', '.hdr'}
        valid_paths = []

        for path in paths:
            path = Path(path)

            if path.suffix.lower() in valid_extensions and path.exists():
                valid_paths.append(path)
            elif path.is_dir():
                # If directory, find all valid images inside
                for ext in valid_extensions:
                    valid_paths.extend(path.glob(f'*{ext}'))
            else:
                print(f"Skipping invalid file: {path}")

        return valid_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        """Load and process a single image"""
        image_path = self.image_paths[idx]

        # Load image
        try:
            image = Image.open(image_path)

            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # Resize if requested
            if self.target_size is not None:
                image = image.resize((self.target_size[1], self.target_size[0]), Image.BILINEAR)

            # Convert to numpy array
            image_np = np.array(image)

            # Normalize to [0, 1]
            if self.normalize:
                image_np = image_np.astype(np.float32) / 255.0

            # Convert to tensor (H, W, C)
            image_tensor = torch.from_numpy(image_np).float()

            return image_tensor, str(image_path)

        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            # Return empty tensor on error
            if self.target_size:
                h, w = self.target_size
            else:
                h, w = 512, 512
            return torch.zeros(h, w, 3), str(image_path)


def create_uv_grid(height, width, device='cpu'):
    """
    Create a grid of UV coordinates for a texture.

    Args:
        height: Image height
        width: Image width
        device: torch device

    Returns:
        UV grid of shape (1, H, W, 2) with values in [0, 1]
    """
    # Create coordinate grids
    v = torch.linspace(0, 1, height, device=device)
    u = torch.linspace(0, 1, width, device=device)

    # Meshgrid
    v_grid, u_grid = torch.meshgrid(v, u, indexing='ij')

    # Stack to create UV coordinates
    uv_grid = torch.stack([u_grid, v_grid], dim=-1)  # (H, W, 2)
    uv_grid = uv_grid.unsqueeze(0)  # (1, H, W, 2)

    return uv_grid


def save_texture(tensor, path, denormalize=True):
    """
    Save a texture tensor as an image file.

    Args:
        tensor: Tensor of shape (H, W, C) or (B, H, W, C)
        path: Output file path
        denormalize: If True, scale from [0,1] to [0,255]
    """
    # Handle batch dimension
    if tensor.dim() == 4:
        tensor = tensor[0]

    # Move to CPU and convert to numpy
    tensor = tensor.detach().cpu().numpy()

    # Denormalize if needed
    if denormalize:
        tensor = np.clip(tensor * 255, 0, 255).astype(np.uint8)
    else:
        tensor = np.clip(tensor, 0, 255).astype(np.uint8)

    # Convert to PIL Image and save
    image = Image.fromarray(tensor)
    image.save(path)
    print(f"Saved texture to {path}")


def load_compressed_texture(path):
    """
    Load a compressed texture bundle (latents + decoder weights).

    Returns:
        Dictionary containing model state and metadata
    """
    data = torch.load(path)
    return data


def save_compressed_texture(model, path, metadata=None):
    """
    Save compressed texture (model weights and latents).

    Args:
        model: Trained LatentTextureCompressor model
        path: Output file path
        metadata: Optional dictionary with additional info
    """
    save_dict = {
        'model_state': model.state_dict(),
        'config': model.config.__dict__,
        'hr_resolution': model.hr_resolution,
        'lr_resolution': model.lr_resolution,
        'image_size': model.image_size,  # Save image dimensions
        'compression_info': model.get_compression_info()
    }

    if metadata:
        save_dict['metadata'] = metadata

    torch.save(save_dict, path)
    print(f"Saved compressed texture to {path}")