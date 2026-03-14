import torch
import numpy as np
from scipy.stats import ttest_rel
from skimage.metrics import structural_similarity as ssim

# ===============================
# SETTINGS
# ===============================
BASELINE_MODEL_PATH = "unet_finetuned_ssim.pth"
PROPOSED_MODEL_PATH = "best_model_stage4_multi.pth"
DATA_DIR = "dataset"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# LOAD MODELS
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
# LOAD TEST DATA
# ===============================
_, _, test_files = create_splits(DATA_DIR)
test_dataset = DICOMDataset(DATA_DIR, test_files)

baseline_psnr = []
proposed_psnr = []

baseline_ssim = []
proposed_ssim = []

mse_loss = torch.nn.MSELoss()

# ===============================
# EVALUATE FULL TEST SET
# ===============================
for i in range(len(test_dataset)):
    ldct, ndct = test_dataset[i]

    ldct_input = ldct.unsqueeze(0).to(device)
    ndct_input = ndct.unsqueeze(0).to(device)

    with torch.no_grad():
        baseline_out = baseline_model(ldct_input)
        proposed_out = proposed_model(ldct_input)

    # PSNR
    mse_baseline = mse_loss(baseline_out, ndct_input)
    mse_proposed = mse_loss(proposed_out, ndct_input)

    psnr_baseline = 10 * torch.log10(1.0 / mse_baseline)
    psnr_proposed = 10 * torch.log10(1.0 / mse_proposed)

    baseline_psnr.append(psnr_baseline.item())
    proposed_psnr.append(psnr_proposed.item())

    # SSIM
    baseline_np = baseline_out.squeeze().cpu().numpy()
    proposed_np = proposed_out.squeeze().cpu().numpy()
    ndct_np = ndct_input.squeeze().cpu().numpy()

    ssim_baseline = ssim(ndct_np, baseline_np, data_range=1.0)
    ssim_proposed = ssim(ndct_np, proposed_np, data_range=1.0)

    baseline_ssim.append(ssim_baseline)
    proposed_ssim.append(ssim_proposed)

# Convert to numpy
baseline_psnr = np.array(baseline_psnr)
proposed_psnr = np.array(proposed_psnr)

baseline_ssim = np.array(baseline_ssim)
proposed_ssim = np.array(proposed_ssim)

# ===============================
# PAIRED T-TEST
# ===============================
psnr_t, psnr_p = ttest_rel(proposed_psnr, baseline_psnr)
ssim_t, ssim_p = ttest_rel(proposed_ssim, baseline_ssim)

# ===============================
# PRINT RESULTS
# ===============================
print("\n===== PSNR Results =====")
print(f"Baseline PSNR: {baseline_psnr.mean():.4f} ± {baseline_psnr.std():.4f}")
print(f"Proposed PSNR: {proposed_psnr.mean():.4f} ± {proposed_psnr.std():.4f}")
print(f"T-value: {psnr_t:.4f}")
print(f"P-value: {psnr_p:.6f}")

print("\n===== SSIM Results =====")
print(f"Baseline SSIM: {baseline_ssim.mean():.4f} ± {baseline_ssim.std():.4f}")
print(f"Proposed SSIM: {proposed_ssim.mean():.4f} ± {proposed_ssim.std():.4f}")
print(f"T-value: {ssim_t:.4f}")
print(f"P-value: {ssim_p:.6f}")

# ===============================
# SIGNIFICANCE CHECK
# ===============================
if psnr_p < 0.05:
    print("\nPSNR improvement is statistically significant (p < 0.05)")
else:
    print("\nPSNR improvement is NOT statistically significant")

if ssim_p < 0.05:
    print("SSIM improvement is statistically significant (p < 0.05)")
else:
    print("SSIM improvement is NOT statistically significant")
