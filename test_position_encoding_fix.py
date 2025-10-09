"""
Test script to verify position encoding fix
"""
import torch
from network import PositionalEncoding

# Create position encoder
pe = PositionalEncoding()

# Test on 2048×2048 image
image_size = (2048, 2048)

# Test UV coordinates
test_uvs = torch.tensor([
    [0.0, 0.0],      # pixel (0, 0)
    [0.001, 0.0],    # pixel (2, 0) - 2 pixels later
    [0.002, 0.0],    # pixel (4, 0) - 4 pixels later
    [0.004, 0.0],    # pixel (8, 0) - 8 pixels later
]).unsqueeze(0)  # (1, 4, 2)

# Encode
encoded = pe(test_uvs, image_size=image_size)
print(f"Encoded shape: {encoded.shape}")  # Should be (1, 4, 16)

# Extract scale=2 encoding
# Scales are [8, 4, 2], with 4 features each
# So: indices 0-3 (scale=8), 4-7 (scale=4), 8-11 (scale=2)
scale2_enc = encoded[0, :, 8]  # (4,) - index 8 is first feature of scale=2

print("\n=== Scale=2 encoding (should have period of 2 pixels) ===")
print(f"pixel 0: {scale2_enc[0].item():.4f}")
print(f"pixel 2: {scale2_enc[1].item():.4f}")
print(f"pixel 4: {scale2_enc[2].item():.4f}")
print(f"pixel 8: {scale2_enc[3].item():.4f}")

# Check periodicity for scale=2 (should repeat every 2 pixels)
print(f"\nperiod check (pixel 0 vs pixel 2): diff = {abs(scale2_enc[0] - scale2_enc[1]).item():.6f}")
print(f"period check (pixel 2 vs pixel 4): diff = {abs(scale2_enc[1] - scale2_enc[2]).item():.6f}")
print("✓ Should be large (different values within period)")

print(f"\nperiod check (pixel 0 vs pixel 4): diff = {abs(scale2_enc[0] - scale2_enc[2]).item():.6f}")
print("✓ Should be ~0 (same value, 2 periods later)")

# Extract scale=8 encoding
scale8_enc = encoded[0, :, 0]  # (4,) - index 0 is first feature of scale=8

print("\n=== Scale=8 encoding (should have period of 8 pixels) ===")
print(f"pixel 0: {scale8_enc[0].item():.4f}")
print(f"pixel 2: {scale8_enc[1].item():.4f}")
print(f"pixel 4: {scale8_enc[2].item():.4f}")
print(f"pixel 8: {scale8_enc[3].item():.4f}")

print(f"\nperiod check (pixel 0 vs pixel 8): diff = {abs(scale8_enc[0] - scale8_enc[3]).item():.6f}")
print("✓ Should be ~0 (same value, 1 period later)")

# More detailed test: consecutive pixels
print("\n=== Detailed test: consecutive pixels (scale=2) ===")
pixels_uv = torch.tensor([[i/2048.0, 0.0] for i in range(5)]).unsqueeze(0)  # pixels 0-4
pixels_enc = pe(pixels_uv, image_size=image_size)[0, :, 8]  # scale=2 encoding (index 8)

for i, val in enumerate(pixels_enc):
    print(f"pixel {i}: {val.item():.4f}")

print("\nExpected: values should alternate (e.g., 1.0, 0.0, -1.0, 0.0, 1.0) showing triangle wave")
print("✓ If values are monotonic (all decreasing), the fix didn't work!")
print("✓ If values oscillate, the fix worked!")
