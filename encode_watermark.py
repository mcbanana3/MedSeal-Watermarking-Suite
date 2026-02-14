# encode_watermark.py
import torch
from PIL import Image
from torchvision import transforms
from watermark_utils import WatermarkEncoder
import os

def load_image_grayscale(path, size=(512, 512)):
    return transforms.ToTensor()(Image.open(path).convert("L").resize(size, Image.BICUBIC)).unsqueeze(0)

def save_tensor_as_image(tensor, path):
    img = transforms.ToPILImage()(tensor.squeeze(0))
    img.save(path, format='PNG')  # ✅ Use PNG for lossless saving

if __name__ == "__main__":
    image_path = "image3.jpg"  # Input X-ray
    out_path = "watermarked_output.png"  # ✅ Save as PNG
    patient_info = "Name: Rajesh Tulasi, ID: 2300, DOB: 2000-01-01"
    secret_key = "SuperSecretKey123!"

    img_tensor = load_image_grayscale(image_path)
    encoder = WatermarkEncoder()
    watermarked_tensor = encoder(img_tensor, patient_info, secret_key)

    save_tensor_as_image(watermarked_tensor, out_path)
    print(f"✅ Watermarked image saved as: {out_path}")
