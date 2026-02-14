import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from watermark_utils import WatermarkEncoder, WatermarkDecoder

def load_image_grayscale(path, size=(512, 512)):
    img = Image.open(path).convert("L").resize(size, resample=Image.BICUBIC)
    return transforms.ToTensor()(img).unsqueeze(0)

def show_image(tensor, title="Image"):
    import numpy as np
    img = tensor.squeeze().cpu().numpy()
    plt.imshow(img, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

def test_pipeline(image_path, patient_info, secret_key):
    print("🔧 Loading image and preparing watermark...")
    img_tensor = load_image_grayscale(image_path)

    print("🧠 Embedding watermark...")
    encoder = WatermarkEncoder()
    watermarked_img = encoder(img_tensor, patient_info, secret_key)

    show_image(img_tensor, "Original Image")
    show_image(watermarked_img, "Watermarked Image")

    print("🔍 Decoding watermark...")
    decoder = WatermarkDecoder()
    decoded_text = decoder(watermarked_img, secret_key)

    print("\n🔓 Decoded Text:\n" + decoded_text)

if __name__ == "__main__":
    image_path = "E:/PYTHON PROJECT/image2.jpg"
    patient_info = "Name: Rajesh Tulasi, ID: 2300, DOB: 2000-01-01"
    secret_key = "SuperSecretKey123!"

    test_pipeline(image_path, patient_info, secret_key)
