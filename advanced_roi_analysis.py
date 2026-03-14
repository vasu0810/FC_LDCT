import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import sobel

# ===============================
# SETTINGS
# ===============================
BASELINE_MODEL_PATH = "unet_finetuned_ssim.pth"
PROPOSED_MODEL_PATH = "best_model_stage4_multi.pth"
DATA_DIR = "dataset"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# LOAD MODEL
# ===============================
from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits

baseline_model = UNet().to(device)
baseline_model.load_state_dict(torch.load(BASELINE_MODEL_PATH, map_location=device))
baseline_model.eval()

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
baseline = baseline_out.squeeze().cpu().numpy()
proposed = proposed_out.squeeze().cpu().numpy()
ndct = ndct.squeeze().cpu().numpy()

# ===============================
# SELECT BONE EDGE ROI
# ===============================
x1, x2 = 260, 380
y1, y2 = 140, 250

ldct_roi = ldct[y1:y2, x1:x2]
baseline_roi = baseline[y1:y2, x1:x2]
proposed_roi = proposed[y1:y2, x1:x2]
ndct_roi = ndct[y1:y2, x1:x2]

# ===============================
# DIFFERENCE MAPS
# ===============================
baseline_diff = np.abs(ndct_roi - baseline_roi)
proposed_diff = np.abs(ndct_roi - proposed_roi)

# ===============================
# EDGE SHARPNESS (Gradient Magnitude)
# ===============================
def compute_edge_strength(img):
    dx = sobel(img, axis=0)
    dy = sobel(img, axis=1)
    grad = np.sqrt(dx**2 + dy**2)
    return np.mean(grad)

baseline_edge = compute_edge_strength(baseline_roi)
proposed_edge = compute_edge_strength(proposed_roi)
ndct_edge = compute_edge_strength(ndct_roi)

# ===============================
# LINE PROFILE (Middle Row)
# ===============================
mid_row = (y2 - y1) // 2

line_baseline = baseline_roi[mid_row, :]
line_proposed = proposed_roi[mid_row, :]
line_ndct = ndct_roi[mid_row, :]

# ===============================
# PLOT EVERYTHING
# ===============================

plt.figure(figsize=(18, 10))

# Zoomed Images
plt.subplot(3, 4, 1)
plt.imshow(ldct_roi, cmap='gray')
plt.title("LDCT Zoom")
plt.axis('off')

plt.subplot(3, 4, 2)
plt.imshow(baseline_roi, cmap='gray')
plt.title("Baseline Zoom")
plt.axis('off')

plt.subplot(3, 4, 3)
plt.imshow(proposed_roi, cmap='gray')
plt.title("FC-UNet Zoom")
plt.axis('off')

plt.subplot(3, 4, 4)
plt.imshow(ndct_roi, cmap='gray')
plt.title("NDCT Zoom")
plt.axis('off')

# Difference Maps
plt.subplot(3, 4, 5)
plt.imshow(baseline_diff, cmap='hot')
plt.title("Baseline Error Map")
plt.axis('off')

plt.subplot(3, 4, 6)
plt.imshow(proposed_diff, cmap='hot')
plt.title("Proposed Error Map")
plt.axis('off')

# Line Profile
plt.subplot(3, 4, 7)
plt.plot(line_ndct, label="NDCT", linewidth=2)
plt.plot(line_baseline, label="Baseline", linestyle='--')
plt.plot(line_proposed, label="Proposed", linestyle='-.')
plt.title("Line Intensity Profile")
plt.legend()

# Edge Sharpness Text
plt.subplot(3, 4, 8)
plt.axis('off')
plt.text(0.1, 0.7, f"NDCT Edge Strength: {ndct_edge:.4f}", fontsize=12)
plt.text(0.1, 0.5, f"Baseline Edge Strength: {baseline_edge:.4f}", fontsize=12)
plt.text(0.1, 0.3, f"Proposed Edge Strength: {proposed_edge:.4f}", fontsize=12)
plt.title("Edge Sharpness Metric")

plt.tight_layout()
plt.savefig("advanced_roi_analysis.png", dpi=300)
plt.show()

print("Advanced analysis saved as advanced_roi_analysis.png")
