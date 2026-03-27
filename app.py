import os
import logging
import threading
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.fft as fft
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
from timm import create_model
from torchvision import transforms

# --- Global Logger Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Model Architecture (Unchanged Core) ---
class DualStreamDeepfakeDetector(nn.Module):
    def __init__(self, model_name: str = 'swin_base_patch4_window7_224') -> None:
        super().__init__()
        self.spatial_net = create_model(model_name, pretrained=False, num_classes=0)
        
        self.freq_net = nn.Sequential(
            nn.BatchNorm2d(3),
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten()
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(1024 + 3136, 1024),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_spatial = self.spatial_net(x)
        x_fft = fft.fftn(x, dim=(-2, -1))
        x_fft = fft.fftshift(x_fft)
        x_fft_mag = torch.log(torch.abs(x_fft) + 1e-6)
        feat_freq = self.freq_net(x_fft_mag)
        combined = torch.cat((feat_spatial, feat_freq), dim=1)
        return self.classifier(combined)

# --- Logic Engine (Unchanged Core) ---
class InferenceEngine:
    def __init__(self, weight_path: str, device: str = None) -> None:
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model(weight_path)
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_model(self, path: str) -> Optional[nn.Module]:
        if not os.path.exists(path):
            logger.error(f"Weights not found: {path}")
            return None
        model = DualStreamDeepfakeDetector()
        try:
            state_dict = torch.load(path, map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            model.to(self.device).eval()
            logger.info(f"Engine ready on {self.device}")
            return model
        except Exception as e:
            logger.error(f"Init error: {e}")
            return None

    def run_detection(self, pil_img: Image.Image) -> Tuple[str, float]:
        if self.model is None: return "Error", 0.0
        try:
            input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                output = self.model(input_tensor)
                prob = torch.sigmoid(output).item()
            is_fake = prob > 0.5
            return ("FAKE", prob) if is_fake else ("REAL", 1.0 - prob)
        except Exception as e:
            logger.error(f"Inference error: {e}")
            return "Failed", 0.0

# --- Desktop GUI Implementation ---
class AppGUI(ctk.CTk):
    def __init__(self, engine: InferenceEngine):
        super().__init__()
        self.engine = engine
        self.image_to_process = None

        # Window Config
        self.title("Deepfake Detection System")
        self.geometry("600x720")
        ctk.set_appearance_mode("dark")

        # UI Layout
        self.label_title = ctk.CTkLabel(self, text="Deepfake Detection System", font=("Roboto", 24, "bold"))
        self.label_title.pack(pady=20)

        self.preview_box = ctk.CTkLabel(self, text="No Image Selected", width=400, height=400, fg_color="#2b2b2b", corner_radius=8)
        self.preview_box.pack(pady=10)

        self.btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.btn_frame.pack(pady=20)

        self.btn_load = ctk.CTkButton(self.btn_frame, text="Load Image", command=self.ui_load_image)
        self.btn_load.pack(side="left", padx=10)

        self.btn_run = ctk.CTkButton(self.btn_frame, text="Run Analysis", command=self.ui_start_thread, state="disabled")
        self.btn_run.pack(side="left", padx=10)

        self.label_result = ctk.CTkLabel(self, text="System: Ready", font=("Roboto", 16))
        self.label_result.pack(pady=10)

    def ui_load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
        if path:
            self.image_to_process = Image.open(path).convert('RGB')
            img_ctk = ctk.CTkImage(self.image_to_process, size=(380, 380))
            self.preview_box.configure(image=img_ctk, text="")
            self.btn_run.configure(state="normal")
            self.label_result.configure(text="Image Loaded", text_color="white")

    def ui_start_thread(self):
        self.label_result.configure(text="Analyzing...", text_color="gold")
        self.btn_run.configure(state="disabled")
        threading.Thread(target=self.ui_run_inference, daemon=True).start()

    def ui_run_inference(self):
        res, conf = self.engine.run_detection(self.image_to_process)
        color = "#ff4b4b" if res == "FAKE" else "#2ecc71"
        self.after(0, lambda: self.label_result.configure(text=f"RESULT: {res} ({conf*100:.2f}%)", text_color=color))
        self.after(0, lambda: self.btn_run.configure(state="normal"))

if __name__ == "__main__":
    # Initialize Core with weight file
    inference_engine = InferenceEngine(weight_path="model_weights.pth")
    
    if inference_engine.model:
        app = AppGUI(inference_engine)
        app.mainloop()
    else:
        print("Model loading failed. Please check 'model_weights.pth'.")