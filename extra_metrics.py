import torch
import numpy as np
from torch.utils.data import DataLoader
from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits
from sklearn.metrics import mean_squared_error

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASELINE_MODEL = "best_model_stage4_multi.pth"
PROPOSED_MODEL = "unet_finetuned_ssim.pth"
ROOT_DIR = "dataset"

# Load dataset
_, _, test_patients = create_splits(ROOT_DIR)
test_dataset = DICOMDataset(ROOT_DIR, test_patients)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# Load models
baseline = UNet(1,1).to(DEVICE)
baseline.load_state_dict(torch.load(BASELINE_MODEL, map_location=DEVICE))
baseline.eval()

proposed = UNet(1,1).to(DEVICE)
proposed.load_state_dict(torch.load(PROPOSED_MODEL, map_location=DEVICE))
proposed.eval()

mae_base = []
mae_prop = []

rmse_base = []
rmse_prop = []

with torch.no_grad():
    for ldct, ndct in test_loader:
        ldct = ldct.to(DEVICE)
        ndct = ndct.to(DEVICE)

        out_base = baseline(ldct)
        out_prop = proposed(ldct)

        gt = ndct.cpu().numpy().flatten()
        base = out_base.cpu().numpy().flatten()
        prop = out_prop.cpu().numpy().flatten()

        mae_base.append(np.mean(np.abs(gt - base)))
        mae_prop.append(np.mean(np.abs(gt - prop)))

        rmse_base.append(np.sqrt(mean_squared_error(gt, base)))
        rmse_prop.append(np.sqrt(mean_squared_error(gt, prop)))

print("===== MAE Comparison =====")
print(f"Baseline MAE: {np.mean(mae_base):.6f}")
print(f"Proposed MAE: {np.mean(mae_prop):.6f}")

print("\n===== RMSE Comparison =====")
print(f"Baseline RMSE: {np.mean(rmse_base):.6f}")
print(f"Proposed RMSE: {np.mean(rmse_prop):.6f}")







