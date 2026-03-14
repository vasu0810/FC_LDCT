import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ===============================
# SETTINGS
# ===============================
BASELINE_MODEL_PATH = "unet_finetuned_ssim.pth"
PROPOSED_MODEL_PATH = "best_model_stage4_multi.pth"
DATA_DIR = "dataset"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ===============================
# LOAD MODEL
# ===============================
from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits

# Baseline model
baseline_model = UNet().to(device)
baseline_model.load_state_dict(torch.load(BASELINE_MODEL_PATH, map_location=device))
baseline_model.eval()

# Proposed model
proposed_model = UNet().to(device)
proposed_model.load_state_dict(torch.load(PROPOSED_MODEL_PATH, map_location=device))
proposed_model.eval()

# ===============================
# LOAD TEST SAMPLE
# ===============================
_, _, test_files = create_splits(DATA_DIR)
test_dataset = DICOMDataset(DATA_DIR, test_files)

ldct, ndct = test_dataset[0]

ldct_input = ldct.unsqueeze(0).to(device)

with torch.no_grad():
    baseline_out = baseline_model(ldct_input)
    proposed_out = proposed_model(ldct_input)

ldct = ldct.squeeze().cpu().numpy()
baseline_out = baseline_out.squeeze().cpu().numpy()
proposed_out = proposed_out.squeeze().cpu().numpy()
ndct = ndct.squeeze().cpu().numpy()

# ===============================
# DEFINE ROIs
# ===============================

# 1️⃣ Soft Tissue Region
soft_roi = (220, 360, 180, 320)

# 2️⃣ Bone Edge Region
bone_roi = (260, 380, 140, 250)

# ===============================
# FUNCTION TO PLOT ROI
# ===============================

def plot_roi_comparison(roi, title_name, save_name):
    x1, x2, y1, y2 = roi

    ldct_zoom = ldct[y1:y2, x1:x2]
    baseline_zoom = baseline_out[y1:y2, x1:x2]
    proposed_zoom = proposed_out[y1:y2, x1:x2]
    ndct_zoom = ndct[y1:y2, x1:x2]

    fig = plt.figure(figsize=(12, 6))

    plt.subplot(2, 4, 1)
    plt.imshow(ldct, cmap='gray')
    plt.gca().add_patch(Rectangle((x1, y1), x2-x1, y2-y1,
                                  edgecolor='red', fill=False, linewidth=2))
    plt.title("LDCT")
    plt.axis('off')

    plt.subplot(2, 4, 2)
    plt.imshow(baseline_out, cmap='gray')
    plt.gca().add_patch(Rectangle((x1, y1), x2-x1, y2-y1,
                                  edgecolor='red', fill=False, linewidth=2))
    plt.title("Baseline UNet")
    plt.axis('off')

    plt.subplot(2, 4, 3)
    plt.imshow(proposed_out, cmap='gray')
    plt.gca().add_patch(Rectangle((x1, y1), x2-x1, y2-y1,
                                  edgecolor='red', fill=False, linewidth=2))
    plt.title("FC-UNet (Proposed)")
    plt.axis('off')

    plt.subplot(2, 4, 4)
    plt.imshow(ndct, cmap='gray')
    plt.gca().add_patch(Rectangle((x1, y1), x2-x1, y2-y1,
                                  edgecolor='red', fill=False, linewidth=2))
    plt.title("NDCT")
    plt.axis('off')

    plt.subplot(2, 4, 5)
    plt.imshow(ldct_zoom, cmap='gray')
    plt.title("LDCT Zoom")
    plt.axis('off')

    plt.subplot(2, 4, 6)
    plt.imshow(baseline_zoom, cmap='gray')
    plt.title("Baseline Zoom")
    plt.axis('off')

    plt.subplot(2, 4, 7)
    plt.imshow(proposed_zoom, cmap='gray')
    plt.title("FC-UNet Zoom")
    plt.axis('off')

    plt.subplot(2, 4, 8)
    plt.imshow(ndct_zoom, cmap='gray')
    plt.title("NDCT Zoom")
    plt.axis('off')

    plt.suptitle(title_name, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_name, dpi=300)
    plt.show()

    print(f"{save_name} saved successfully!")

# ===============================
# GENERATE BOTH ROIs
# ===============================

plot_roi_comparison(soft_roi,
                    "Soft Tissue Region Comparison",
                    "zoom_soft_tissue.png")

plot_roi_comparison(bone_roi,
                    "Bone Edge Region Comparison",
                    "zoom_bone_edge.png")
