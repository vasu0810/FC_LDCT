import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from skimage.metrics import structural_similarity as ssim

from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits

# ======================
# SETTINGS
# ======================
MODEL_PATH = "best_model_stage4_multi.pth"
BATCH_SIZE = 1
data_dir = "dataset"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# DATA
# ======================
train_files, val_files, test_files = create_splits(data_dir)

test_dataset = DICOMDataset(data_dir, test_files)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ======================
# MODEL
# ======================
model = UNet().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

mse_loss = nn.MSELoss()

total_psnr = 0
total_ssim = 0

with torch.no_grad():
    for ldct, ndct in test_loader:

        ldct = ldct.to(device)
        ndct = ndct.to(device)

        output = model(ldct)

        # ===== PSNR =====
        mse = mse_loss(output, ndct)
        psnr = 10 * torch.log10(1.0 / mse)
        total_psnr += psnr.item()

        # ===== SSIM =====
        output_np = output.cpu().numpy().squeeze()
        ndct_np = ndct.cpu().numpy().squeeze()

        ssim_value = ssim(ndct_np, output_np, data_range=1.0)
        total_ssim += ssim_value

avg_psnr = total_psnr / len(test_loader)
avg_ssim = total_ssim / len(test_loader)

print("Average PSNR:", round(avg_psnr, 4))
print("Average SSIM:", round(avg_ssim, 4))
