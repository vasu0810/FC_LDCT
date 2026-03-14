import torch
import numpy as np
from torch.utils.data import DataLoader
from scipy.stats import ttest_rel
from pytorch_msssim import ssim
from skimage.metrics import peak_signal_noise_ratio as compare_psnr

from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits

# =====================================================
# SETTINGS
# =====================================================
BASELINE_MODEL = "best_model_stage4_multi.pth"
PROPOSED_MODEL = "unet_finetuned_ssim.pth"

ROOT_DIR = "dataset"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)

# =====================================================
# DATASET
# =====================================================
_, _, test_patients = create_splits(ROOT_DIR)
test_dataset = DICOMDataset(ROOT_DIR, test_patients)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

print("Test Samples:", len(test_dataset))

# =====================================================
# LOAD MODELS
# =====================================================
baseline_model = UNet(1, 1).to(DEVICE)
baseline_model.load_state_dict(torch.load(BASELINE_MODEL, map_location=DEVICE))
baseline_model.eval()

proposed_model = UNet(1, 1).to(DEVICE)
proposed_model.load_state_dict(torch.load(PROPOSED_MODEL, map_location=DEVICE))
proposed_model.eval()

print("Models loaded successfully")

# =====================================================
# EVALUATION
# =====================================================
baseline_psnr = []
proposed_psnr = []

baseline_ssim = []
proposed_ssim = []

with torch.no_grad():
    for ldct, ndct in test_loader:

        ldct = ldct.to(DEVICE)
        ndct = ndct.to(DEVICE)

        out_base = baseline_model(ldct)
        out_prop = proposed_model(ldct)

        base_np = out_base.squeeze().cpu().numpy()
        prop_np = out_prop.squeeze().cpu().numpy()
        gt_np = ndct.squeeze().cpu().numpy()

        # PSNR
        baseline_psnr.append(compare_psnr(gt_np, base_np, data_range=1.0))
        proposed_psnr.append(compare_psnr(gt_np, prop_np, data_range=1.0))

        # SSIM
        baseline_ssim.append(ssim(out_base, ndct, data_range=1.0, size_average=True).item())
        proposed_ssim.append(ssim(out_prop, ndct, data_range=1.0, size_average=True).item())

# Convert to numpy
baseline_psnr = np.array(baseline_psnr)
proposed_psnr = np.array(proposed_psnr)

baseline_ssim = np.array(baseline_ssim)
proposed_ssim = np.array(proposed_ssim)

# =====================================================
# STATISTICAL TEST
# =====================================================
psnr_t, psnr_p = ttest_rel(proposed_psnr, baseline_psnr)
ssim_t, ssim_p = ttest_rel(proposed_ssim, baseline_ssim)

# =====================================================
# PRINT RESULTS
# =====================================================
print("\n==============================")
print("Statistical Validation Results")
print("==============================")

print("\nPSNR Comparison:")
print(f"Baseline Mean ± Std: {baseline_psnr.mean():.4f} ± {baseline_psnr.std():.4f}")
print(f"Proposed Mean ± Std: {proposed_psnr.mean():.4f} ± {proposed_psnr.std():.4f}")
print(f"T-statistic: {psnr_t:.4f}")
print(f"P-value: {psnr_p:.6f}")

print("\nSSIM Comparison:")
print(f"Baseline Mean ± Std: {baseline_ssim.mean():.4f} ± {baseline_ssim.std():.4f}")
print(f"Proposed Mean ± Std: {proposed_ssim.mean():.4f} ± {proposed_ssim.std():.4f}")
print(f"T-statistic: {ssim_t:.4f}")
print(f"P-value: {ssim_p:.6f}")

if psnr_p < 0.05:
    print("\nPSNR improvement is statistically significant (p < 0.05)")

if ssim_p < 0.05:
    print("SSIM improvement is statistically significant (p < 0.05)")
