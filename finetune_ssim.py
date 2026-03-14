import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from pytorch_msssim import ssim
from skimage.metrics import peak_signal_noise_ratio as compare_psnr

from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits

# =====================================================
# SETTINGS
# =====================================================
PRETRAINED_MODEL = "best_model_stage4_multi.pth"  # change if needed
NEW_MODEL_SAVE = "unet_finetuned_ssim.pth"

EPOCHS = 8
BATCH_SIZE = 16
LEARNING_RATE = 5e-5   # smaller LR for fine-tuning
LAMBDA_SSIM = 0.3
ROOT_DIR = "dataset"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# =====================================================
# DATASET
# =====================================================
train_patients, val_patients, _ = create_splits(ROOT_DIR)

train_dataset = DICOMDataset(ROOT_DIR, train_patients)
val_dataset = DICOMDataset(ROOT_DIR, val_patients)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

print("Train Samples:", len(train_dataset))
print("Val Samples:", len(val_dataset))

# =====================================================
# MODEL
# =====================================================
model = UNet(in_channels=1, out_channels=1).to(DEVICE)

model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=DEVICE))
print("Pretrained model loaded successfully")

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.MSELoss()

best_psnr = 0.0

# =====================================================
# FINE-TUNING LOOP
# =====================================================
for epoch in range(EPOCHS):

    model.train()
    total_loss = 0.0

    for i, (ldct, ndct) in enumerate(train_loader):

        if i % 50 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] - Batch {i}/{len(train_loader)}")

        ldct = ldct.to(DEVICE)
        ndct = ndct.to(DEVICE)

        optimizer.zero_grad()

        output = model(ldct)

        mse_loss = criterion(output, ndct)
        ssim_loss = 1 - ssim(output, ndct, data_range=1.0, size_average=True)

        loss = mse_loss + LAMBDA_SSIM * ssim_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    # ---------------- VALIDATION ----------------
    model.eval()
    val_psnr_list = []

    with torch.no_grad():
        for ldct, ndct in val_loader:

            ldct = ldct.to(DEVICE)
            ndct = ndct.to(DEVICE)

            output = model(ldct)

            output_np = output.squeeze().cpu().numpy()
            ndct_np = ndct.squeeze().cpu().numpy()

            psnr = compare_psnr(ndct_np, output_np, data_range=1.0)
            val_psnr_list.append(psnr)

    avg_val_psnr = np.mean(val_psnr_list)

    print(f"\nEpoch [{epoch+1}/{EPOCHS}] Completed")
    print(f"Train Loss: {avg_train_loss:.4f}")
    print(f"Validation PSNR: {avg_val_psnr:.4f}")

    # Save best model
    if avg_val_psnr > best_psnr:
        best_psnr = avg_val_psnr
        torch.save(model.state_dict(), NEW_MODEL_SAVE)
        print("✅ Fine-tuned model saved!")

print("\nFine-tuning completed.")
print("Best Validation PSNR:", best_psnr)
