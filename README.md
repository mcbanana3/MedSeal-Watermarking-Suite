# MedSeal Watermarking Suite

MedSeal Watermarking Suite is a lightweight medical image watermarking tool with both GUI and CLI workflows. It embeds patient metadata into grayscale medical images using a key-based patch and can decode it later with the same key.

## Features
- GUI for loading images and encoding/decoding watermarks
- CLI scripts for batch or scripted runs
- Lossless PNG output for reliable decoding
- Simple key-based embedding and extraction

## Requirements
- Python 3.8+
- torch
- torchvision
- pillow
- numpy
- tkinter (bundled with most Python installs on Windows)

Install dependencies:

```bash
pip install torch torchvision pillow numpy
```

## Quick Start

### GUI
Run the desktop app:

```bash
python watermarking_gui.py
```

### CLI Encode

```bash
python encode_watermark.py
```

Edit these variables in [encode_watermark.py](encode_watermark.py) as needed:
- `image_path`
- `out_path`
- `patient_info`
- `secret_key`

### CLI Decode

```bash
python decode_watermark.py
```

Edit these variables in [decode_watermark.py](decode_watermark.py) as needed:
- `image_path`
- `secret_key`

### Test Pipeline

```bash
python test_watermarking.py
```

## Project Structure
- [watermarking_gui.py](watermarking_gui.py): GUI application
- [encode_watermark.py](encode_watermark.py): CLI encoder
- [decode_watermark.py](decode_watermark.py): CLI decoder
- [test_watermarking.py](test_watermarking.py): End-to-end demo
- [watermark_utils.py](watermark_utils.py): Core encoder/decoder logic

## Notes
- Use PNG output for lossless storage and accurate decoding.
- Decoding requires the same secret key used during encoding.
- Images are processed in grayscale and resized to a fixed size for consistency.
