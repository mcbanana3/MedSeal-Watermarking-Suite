# decode_watermark.py
import torch
from PIL import Image
from torchvision import transforms
from watermark_utils import WatermarkDecoder

def load_image_grayscale(path, size=(512, 512)):
    return transforms.ToTensor()(Image.open(path).convert("L").resize(size, Image.BICUBIC)).unsqueeze(0)

if __name__ == "__main__":
    image_path = "watermarked_output.png"  # Make sure it's PNG!
    secret_key = "SuperSecretKey123!"

    img_tensor = load_image_grayscale(image_path)
    decoder = WatermarkDecoder()
    decoded_text = decoder(img_tensor, secret_key)

    print("\n🔓 Decoded Patient Info:")
    print(decoded_text)
    print("✅ Decoding complete.")
    print("🔍 Check the console for decoded text.")