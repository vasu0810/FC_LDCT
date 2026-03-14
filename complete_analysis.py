import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits

# =============================
# SETTINGS
# =============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASELINE_MODEL = "best_model_stage4_multi.pth"
PROPOSED_MODEL = "unet_finetuned_ssim.pth"
ROOT_DIR = "dataset"

# =============================
# LOAD DATA
# =============================
_, _, test_patients = create_splits(ROOT_DIR)
test_dataset = DICOMDataset(ROOT_DIR, test_patients)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# =============================
# LOAD MODELS
# =============================
baseline = UNet(1,1).to(DEVICE)
baseline.load_state_dict(torch.load(BASELINE_MODEL, map_location=DEVICE))
baseline.eval()

proposed = UNet(1,1).to(DEVICE)
proposed.load_state_dict(torch.load(PROPOSED_MODEL, map_location=DEVICE))
proposed.eval()

print("Models loaded successfully")
print(f"Total test samples: {len(test_loader)}")

# =============================
# METRICS STORAGE
# =============================
psnr_base, psnr_prop = [], []
ssim_base, ssim_prop = [], []
mae_base, mae_prop = [], []
rmse_base, rmse_prop = [], []

# =============================
# EVALUATION LOOP
# =============================
with torch.no_grad():
    for i, (ldct, ndct) in enumerate(test_loader):

        if i % 100 == 0:
            print(f"Processing sample {i}/{len(test_loader)}")

        ldct = ldct.to(DEVICE)
        ndct = ndct.to(DEVICE)

        out_base = baseline(ldct)
        out_prop = proposed(ldct)

        gt = ndct.squeeze().cpu().numpy()
        base = out_base.squeeze().cpu().numpy()
        prop = out_prop.squeeze().cpu().numpy()

        # PSNR
        mse_base = np.mean((gt - base) ** 2)
        mse_prop = np.mean((gt - prop) ** 2)

        psnr_base.append(10 * np.log10(1.0 / mse_base))
        psnr_prop.append(10 * np.log10(1.0 / mse_prop))

        # SSIM
        ssim_base.append(ssim(gt, base, data_range=1.0))
        ssim_prop.append(ssim(gt, prop, data_range=1.0))

        # MAE
        mae_base.append(np.mean(np.abs(gt - base)))
        mae_prop.append(np.mean(np.abs(gt - prop)))

        # RMSE
        rmse_base.append(np.sqrt(mean_squared_error(gt.flatten(), base.flatten())))
        rmse_prop.append(np.sqrt(mean_squared_error(gt.flatten(), prop.flatten())))

        # Save one visual example
        if i == 5:
            ldct_np = ldct.squeeze().cpu().numpy()

            # Visual comparison
            plt.figure(figsize=(15,5))
            titles = ["LDCT", "Baseline", "Proposed", "NDCT"]
            images = [ldct_np, base, prop, gt]

            for j in range(4):
                plt.subplot(1,4,j+1)
                plt.imshow(images[j], cmap='gray')
                plt.title(titles[j])
                plt.axis("off")

            plt.tight_layout()
            plt.savefig("visual_comparison.png", dpi=300)
            plt.close()

            # Error heatmap
            diff_base = np.abs(base - gt)
            diff_prop = np.abs(prop - gt)

            plt.figure(figsize=(10,4))
            plt.subplot(1,2,1)
            plt.imshow(diff_base, cmap='hot')
            plt.title("Baseline Error")
            plt.axis("off")

            plt.subplot(1,2,2)
            plt.imshow(diff_prop, cmap='hot')
            plt.title("Proposed Error")
            plt.axis("off")

            plt.tight_layout()
            plt.savefig("error_heatmap.png", dpi=300)
            plt.close()

            # Zoom ROI
            roi = (slice(200,350), slice(200,350))

            plt.figure(figsize=(15,5))
            for j in range(4):
                plt.subplot(1,4,j+1)
                plt.imshow(images[j][roi], cmap='gray')
                plt.title(titles[j] + " Zoom")
                plt.axis("off")

            plt.tight_layout()
            plt.savefig("zoom_comparison.png", dpi=300)
            plt.close()

# =============================
# PRINT RESULTS
# =============================
print("\n===== FINAL METRICS =====")

print("\nPSNR:")
print(f"Baseline: {np.mean(psnr_base):.4f} ± {np.std(psnr_base):.4f}")
print(f"Proposed: {np.mean(psnr_prop):.4f} ± {np.std(psnr_prop):.4f}")

print("\nSSIM:")
print(f"Baseline: {np.mean(ssim_base):.4f} ± {np.std(ssim_base):.4f}")
print(f"Proposed: {np.mean(ssim_prop):.4f} ± {np.std(ssim_prop):.4f}")

print("\nMAE:")
print(f"Baseline: {np.mean(mae_base):.6f}")
print(f"Proposed: {np.mean(mae_prop):.6f}")

print("\nRMSE:")
print(f"Baseline: {np.mean(rmse_base):.6f}")
print(f"Proposed: {np.mean(rmse_prop):.6f}")

print("\nAnalysis completed successfully.")
