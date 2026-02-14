# watermark_utils.py
import torch
import torch.nn as nn
import numpy as np
import hashlib

PATCH_H, PATCH_W = 4, 32  # 128 characters (max)

def key_to_coords(key, image_shape):
    h, w = image_shape
    seed = int(hashlib.sha256(key.encode()).hexdigest(), 16) % (2**32)
    rng = torch.Generator().manual_seed(seed)
    x = torch.randint(0, h - PATCH_H, (1,), generator=rng).item()
    y = torch.randint(0, w - PATCH_W, (1,), generator=rng).item()
    return x, y

def text_to_tensor(text, max_chars=PATCH_H * PATCH_W):
    text = text[:max_chars].ljust(max_chars)
    ascii_vals = [ord(c)/255.0 for c in text]
    tensor = torch.tensor(ascii_vals, dtype=torch.float32).view(1, 1, PATCH_H, PATCH_W)
    return tensor

def tensor_to_text(tensor):
    chars = (tensor.reshape(-1).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    return bytes(chars).decode('utf-8', errors='ignore').strip()

class WatermarkEncoder(nn.Module):
    def forward(self, image, text, key):
        patch = text_to_tensor(text)
        x, y = key_to_coords(key, image.shape[2:])
        watermarked = image.clone()
        watermarked[:, :, x:x+PATCH_H, y:y+PATCH_W] = patch
        return watermarked

class WatermarkDecoder(nn.Module):
    def forward(self, image, key):
        x, y = key_to_coords(key, image.shape[2:])
        patch = image[:, :, x:x+PATCH_H, y:y+PATCH_W]
        return tensor_to_text(patch)
