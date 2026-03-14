import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits

# =============================
# SETTINGS
# =============================
BASELINE_MODEL = "best_model_stage4_multi.pth"
PROPOSED_MODEL = "unet_finetuned_ssim.pth"
ROOT_DIR = "dataset"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# DATASET
# =============================
_, _, test_patients = create_splits(ROOT_DIR)
test_dataset = DICOMDataset(ROOT_DIR, test_patients)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# =============================
# LOAD MODELS
# =============================
baseline_model = UNet(1, 1).to(DEVICE)
baseline_model.load_state_dict(torch.load(BASELINE_MODEL, map_location=DEVICE))
baseline_model.eval()

proposed_model = UNet(1, 1).to(DEVICE)
proposed_model.load_state_dict(torch.load(PROPOSED_MODEL, map_location=DEVICE))
proposed_model.eval()

print("Models loaded successfully")

# =============================
# GENERATE FIGURES
# =============================
with torch.no_grad():
    for i, (ldct, ndct) in enumerate(test_loader):

        if i == 5:  # Change index if you want different sample
            ldct = ldct.to(DEVICE)
            ndct = ndct.to(DEVICE)

            baseline_out = baseline_model(ldct)
            proposed_out = proposed_model(ldct)

            ldct_np = ldct.squeeze().cpu().numpy()
            baseline_np = baseline_out.squeeze().cpu().numpy()
            proposed_np = proposed_out.squeeze().cpu().numpy()
            ndct_np = ndct.squeeze().cpu().numpy()

            plt.figure(figsize=(15,5))

            plt.subplot(1,4,1)
            plt.imshow(ldct_np, cmap='gray')
            plt.title("LDCT")
            plt.axis("off")

            plt.subplot(1,4,2)
            plt.imshow(baseline_np, cmap='gray')
            plt.title("Baseline UNet")
            plt.axis("off")

            plt.subplot(1,4,3)
            plt.imshow(proposed_np, cmap='gray')
            plt.title("Proposed Model")
            plt.axis("off")

            plt.subplot(1,4,4)
            plt.imshow(ndct_np, cmap='gray')
            plt.title("NDCT (Ground Truth)")
            plt.axis("off")

            plt.tight_layout()
            plt.savefig("comparison_figure.png", dpi=300)
            plt.show()

            break
