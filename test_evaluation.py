import torch
import numpy as np
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits

# =====================================================
# SETTINGS
# =====================================================
MODEL_PATH = "unet_finetuned_ssim.pth"
ROOT_DIR = "dataset"
BATCH_SIZE = 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)

# =====================================================
# DATASET
# =====================================================
train_patients, val_patients, test_patients = create_splits(ROOT_DIR)
test_dataset = DICOMDataset(ROOT_DIR, test_patients)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print("Test Samples:", len(test_dataset))

# =====================================================
# MODEL
# =====================================================
model = UNet(in_channels=1, out_channels=1)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

print("Model Loaded Successfully")

# =====================================================
# EVALUATION
# =====================================================
psnr_list = []
ssim_list = []

print("\nStarting Evaluation...\n")

with torch.no_grad():
    for i, (ldct, ndct) in enumerate(test_loader):

        if i % 100 == 0:
            print(f"Processing sample {i}/{len(test_loader)}")

        ldct = ldct.to(DEVICE)
        ndct = ndct.to(DEVICE)

        output = model(ldct)

        # Convert to numpy
        output_np = output.squeeze().cpu().numpy()
        ndct_np = ndct.squeeze().cpu().numpy()

        # IMPORTANT: DO NOT renormalize here
        psnr = compare_psnr(ndct_np, output_np, data_range=1.0)
        ssim = compare_ssim(ndct_np, output_np, data_range=1.0)

        psnr_list.append(psnr)
        ssim_list.append(ssim)

# =====================================================
# RESULTS
# =====================================================
mean_psnr = np.mean(psnr_list)
std_psnr = np.std(psnr_list)

mean_ssim = np.mean(ssim_list)
std_ssim = np.std(ssim_list)

print("\n==============================")
print("Final Evaluation Results")
print("==============================")
print(f"PSNR  : {mean_psnr:.4f} ± {std_psnr:.4f}")
print(f"SSIM  : {mean_ssim:.4f} ± {std_ssim:.4f}")
print("==============================")
