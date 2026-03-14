import os
import torch
import matplotlib.pyplot as plt
import numpy as np

# ==============================
# CONFIGURATION
# ==============================

BASELINE_MODEL_PATH = "unet_finetuned_ssim.pth"
PROPOSED_MODEL_PATH = "best_model_stage4_multi.pth"
DATA_DIR = "dataset"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==============================
# CHECK MODEL FILES
# ==============================

if not os.path.exists(BASELINE_MODEL_PATH):
    raise FileNotFoundError(f"Baseline model not found: {BASELINE_MODEL_PATH}")

if not os.path.exists(PROPOSED_MODEL_PATH):
    raise FileNotFoundError(f"Proposed model not found: {PROPOSED_MODEL_PATH}")

# ==============================
# LOAD MODEL ARCHITECTURE
# ==============================

from models.unet_model import UNet

# Baseline UNet
baseline_model = UNet().to(device)
baseline_model.load_state_dict(torch.load(BASELINE_MODEL_PATH, map_location=device))
baseline_model.eval()

# Proposed FC-UNet (same architecture, different training)
proposed_model = UNet().to(device)
proposed_model.load_state_dict(torch.load(PROPOSED_MODEL_PATH, map_location=device))
proposed_model.eval()

print("Models loaded successfully.")

# ==============================
# LOAD TEST SAMPLE
# ==============================

from data.dicom_dataset import DICOMDataset, create_splits

train_files, val_files, test_files = create_splits(DATA_DIR)
test_dataset = DICOMDataset(DATA_DIR, test_files)

# Take first test image
ldct, ndct = test_dataset[0]

ldct = ldct.unsqueeze(0).to(device)
ndct = ndct.unsqueeze(0).to(device)

# ==============================
# INFERENCE
# ==============================

with torch.no_grad():
    baseline_output = baseline_model(ldct)
    proposed_output = proposed_model(ldct)

# Convert to numpy
ldct_img = ldct.cpu().squeeze().numpy()
baseline_img = baseline_output.cpu().squeeze().numpy()
proposed_img = proposed_output.cpu().squeeze().numpy()
ndct_img = ndct.cpu().squeeze().numpy()

# ==============================
# VISUALIZATION (IEEE STYLE)
# ==============================

plt.figure(figsize=(16, 5))

titles = [
    "LDCT (Input)",
    "UNet (Baseline)",
    "FC-UNet (Proposed)",
    "NDCT (Ground Truth)"
]

images = [ldct_img, baseline_img, proposed_img, ndct_img]

for i in range(4):
    plt.subplot(1, 4, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i], fontsize=12)
    plt.axis('off')

plt.tight_layout()
plt.savefig("ieee_visual_comparison.png", dpi=300, bbox_inches='tight')
plt.show()

print("Visualization saved as ieee_visual_comparison.png")
