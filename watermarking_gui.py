import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import os

# ============================
# Utility Functions
# ============================

def text_to_tensor(text, shape=(1, 1, 32, 32)):
    max_bytes = np.prod(shape)
    text_bytes = text.encode('utf-8')[:max_bytes]
    padded = text_bytes + b'\0' * (max_bytes - len(text_bytes))
    arr = np.frombuffer(padded, dtype=np.uint8).astype(np.float32) / 255.0
    return torch.tensor(arr).view(shape)

def tensor_to_text(tensor):
    arr = (tensor.reshape(-1).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    try:
        return bytes(arr).split(b'\0', 1)[0].decode('utf-8')
    except:
        return "[Decoding Error]"

def load_image(path, size=(256, 256)):
    img = Image.open(path).convert("L").resize(size)
    transform = transforms.ToTensor()
    return transform(img)

def tensor_to_pil(tensor):
    array = (tensor.squeeze().detach().cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(array)

# ============================
# Watermark Model
# ============================

class WatermarkEncoder(nn.Module):
    def forward(self, x, text, key):
        patch = text_to_tensor(text)
        watermark_tensor = F.interpolate(patch, size=x.shape[2:], mode='bilinear', align_corners=False)
        return torch.clamp(x + 0.01 * watermark_tensor, 0, 1)

class WatermarkDecoder(nn.Module):
    def forward(self, x, key):
        patch = x[:, :, :32, :32]  # Assume watermark is embedded in top-left
        return tensor_to_text(patch)

# ============================
# GUI Application
# ============================

class WatermarkApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MedSeal Watermarking Suite")
        self.root.geometry("850x600")
        self.root.config(bg="#1e1e2f")

        self.encoder = WatermarkEncoder()
        self.decoder = WatermarkDecoder()

        self.original_img = None
        self.watermarked_tensor = None
        self.secret_key = "SuperSecret123"  # 🔐 Hardcoded for now

        self.build_gui()

    def build_gui(self):
        title = tk.Label(self.root, text="MedSeal Medical Image Watermarking", bg="#1e1e2f", fg="white",
                         font=("Helvetica", 20, "bold"))
        title.pack(pady=15)

        # Upload Button
        btn_upload = tk.Button(self.root, text="Upload Medical Image", command=self.upload_image,
                               font=("Helvetica", 12), bg="#3a3a5c", fg="white", padx=10, pady=5)
        btn_upload.pack()

        # Canvas to Show Images
        self.canvas = tk.Canvas(self.root, width=512, height=256, bg="white")
        self.canvas.pack(pady=15)

        # Text Field for Patient Info
        self.text_info = tk.Text(self.root, height=4, width=50, font=("Courier", 10))
        self.text_info.pack()
        self.text_info.insert("1.0", "Enter patient info...")

        # Buttons
        frame = tk.Frame(self.root, bg="#1e1e2f")
        frame.pack(pady=10)

        tk.Button(frame, text="Encode Watermark", command=self.encode_watermark,
                  font=("Helvetica", 12), bg="#2d7d46", fg="white", padx=15).grid(row=0, column=0, padx=10)
        tk.Button(frame, text="Decode Watermark", command=self.decode_watermark,
                  font=("Helvetica", 12), bg="#8358a0", fg="white", padx=15).grid(row=0, column=1, padx=10)

        self.output_label = tk.Label(self.root, text="", bg="#1e1e2f", fg="lightgreen",
                                     font=("Courier", 12))
        self.output_label.pack(pady=10)

    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
        if not file_path:
            return
        tensor = load_image(file_path)
        self.original_img = tensor
        img = tensor_to_pil(tensor)
        img = img.resize((256, 256))
        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img)

    def encode_watermark(self):
        if self.original_img is None:
            messagebox.showerror("Error", "Please upload an image first.")
            return

        patient_info = self.text_info.get("1.0", "end").strip()
        if not patient_info:
            messagebox.showerror("Error", "Please enter patient info.")
            return

        with torch.no_grad():
            watermarked_tensor = self.encoder(self.original_img.unsqueeze(0), patient_info, self.secret_key)
        self.watermarked_tensor = watermarked_tensor

        watermarked_img = tensor_to_pil(watermarked_tensor.squeeze(0))
        watermarked_img = watermarked_img.resize((256, 256))
        self.tk_img = ImageTk.PhotoImage(watermarked_img)
        self.canvas.create_image(256, 0, anchor=tk.NW, image=self.tk_img)

        messagebox.showinfo("Success", "Watermark embedded successfully.")

    def decode_watermark(self):
        if self.watermarked_tensor is None:
            messagebox.showerror("Error", "No watermarked image to decode.")
            return

        with torch.no_grad():
            decoded = self.decoder(self.watermarked_tensor, self.secret_key)

        self.output_label.config(text=f"🔓 Decoded Info:\n{decoded}")

# ============================
# Run App
# ============================

if __name__ == "__main__":
    root = tk.Tk()
    app = WatermarkApp(root)
    root.mainloop()
