# Deepfake Detection System

A real-time deepfake detection desktop app powered by a Dual-Stream Neural Network for high-confidence inference.

---

##  System Demonstration

![System Demo](demo.gif)

---

## Core Architecture

Traditional CNNs often struggle to detect highly realistic deepfakes as they only focus on pixel-level anomalies. This system overcomes that limitation by utilizing a dual-branch architecture:

1. **Spatial Stream (Swin Transformer):** Extracts long-range structural and textural inconsistencies in the RGB domain.
2. **Frequency Stream (2D-FFT & CNN):** Converts the image into a log-magnitude frequency spectrum using Fast Fourier Transform. This acts as a "signal processing" filter to capture high-frequency artifacts left by AI generative models (GANs/Diffusion models).

---

## Quick Start

### Prerequisites
Ensure you have Python installed, then install the required dependencies:

```bash
pip install -r requirements.txt
```

### Run the Application
Start the desktop application via terminal:

```bash
python app.py
```

*(Download the model `model_weights.pth` from **[Google Drive](https://drive.google.com/file/d/1ma9LXhe6OPJG-_YkFoaT3DWZ-gk5dZH8/view?usp=drive_link)** and place it in the root folder.)*
---

## Algorithm Training & Research

The core model training, hyperparameter tuning, and cross-dataset evaluation were conducted separately. 

🔗 **[View the full training pipeline and experimental results on Kaggle]([https://www.kaggle.com/code/fantasticbrad/deepfake-detection-system])**