import torch
import matplotlib.pyplot as plt
import os

# ==============================
# DEVICE SETUP
# ==============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==============================
# LOAD MODEL ARCHITECTURE
# ==============================

from models.unet_model import UNet

# ==============================
# LOAD MODELS
# ==============================

# ---- Baseline Model ----
baseline_path = "baseline_unet_best.pth"

baseline_model = UNet().to(device)

if os.path.exists(baseline_path):
    baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
    baseline_model.eval()
    print("Baseline model loaded successfully.")
else:
    baseline_model = None
    print("Baseline model NOT found. Skipping baseline visualization.")

# ---- Proposed Model (FC-UNet) ----
proposed_path = "best_model_stage4_multi.pth"

proposed_model = UNet().to(device)
proposed_model.load_state_dict(torch.load(proposed_path, map_location=device))
proposed_model.eval()

print("Proposed model loaded successfully.")

# ==============================
# LOAD TEST SAMPLE
# ==============================

from data.dicom_dataset import DICOMDataset, create_splits

data_dir = "dataset"
train_files, val_files, test_files = create_splits(data_dir)

test_dataset = DICOMDataset(data_dir, test_files)

ldct, ndct = test_dataset[0]   # First test slice

ldct = ldct.unsqueeze(0).to(device)
ndct = ndct.unsqueeze(0).to(device)

# ==============================
# MODEL INFERENCE
# ==============================

with torch.no_grad():

    if baseline_model is not None:
        baseline_output = baseline_model(ldct)

    proposed_output = proposed_model(ldct)

# Move to CPU
ldct = ldct.cpu().squeeze().numpy()
ndct = ndct.cpu().squeeze().numpy()

if baseline_model is not None:
    baseline_output = baseline_output.cpu().squeeze().numpy()

proposed_output = proposed_output.cpu().squeeze().numpy()

# ==============================
# VISUALIZATION
# ==============================

plt.figure(figsize=(14, 6))

# LDCT
plt.subplot(1, 4, 1)
plt.imshow(ldct, cmap='gray')
plt.title("LDCT (Input)")
plt.axis("off")

# Baseline UNet (if exists)
if baseline_model is not None:
    plt.subplot(1, 4, 2)
    plt.imshow(baseline_output, cmap='gray')
    plt.title("UNet (Baseline)")
    plt.axis("off")
else:
    plt.subplot(1, 4, 2)
    plt.imshow(ldct, cmap='gray')
    plt.title("Baseline Not Available")
    plt.axis("off")

# Proposed FC-UNet
plt.subplot(1, 4, 3)
plt.imshow(proposed_output, cmap='gray')
plt.title("FC-UNet (Proposed)")
plt.axis("off")

# Ground Truth
plt.subplot(1, 4, 4)
plt.imshow(ndct, cmap='gray')
plt.title("NDCT (Ground Truth)")
plt.axis("off")

plt.tight_layout(pad=2)

plt.savefig("Visual_Comparison.png", dpi=300, bbox_inches="tight")
plt.show()

print("Visualization saved as Visual_Comparison.png")
