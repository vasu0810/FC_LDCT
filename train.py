import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch import amp

from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits
from losses.frequency_loss import frequency_loss

# ===============================
# SETTINGS
# ===============================
EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
MODEL_PATH = "best_model_stage4_multi.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ===============================
# DATA
# ===============================
data_dir = "dataset"

train_files, val_files, test_files = create_splits(data_dir)

train_dataset = DICOMDataset(data_dir, train_files)
val_dataset = DICOMDataset(data_dir, val_files)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True if device.type == "cuda" else False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=2,
    pin_memory=True if device.type == "cuda" else False
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

# ===============================
# MODEL
# ===============================
model = UNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
mse_loss = nn.MSELoss()

scaler = amp.GradScaler("cuda") if device.type == "cuda" else None

best_val_psnr = 0

# ===============================
# TRAINING LOOP
# ===============================
for epoch in range(EPOCHS):

    print(f"\n========== Epoch {epoch+1}/{EPOCHS} ==========")
    model.train()

    running_loss = 0

    for batch_idx, (ldct, ndct) in enumerate(train_loader):

        ldct = ldct.to(device, non_blocking=True)
        ndct = ndct.to(device, non_blocking=True)

        optimizer.zero_grad()

        # ================= AMP =================
        if device.type == "cuda":
            with amp.autocast("cuda"):
                output = model(ldct)
                loss_mse = mse_loss(output, ndct)
                loss_freq = frequency_loss(output.float(), ndct.float())
                loss = loss_mse + 0.1 * loss_freq

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            output = model(ldct)
            loss_mse = mse_loss(output, ndct)
            loss_freq = frequency_loss(output.float(), ndct.float())
            loss = loss_mse + 0.1 * loss_freq

            loss.backward()
            optimizer.step()

        running_loss += loss.item()

        if batch_idx % 20 == 0:
            print(f"Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")

    avg_train_loss = running_loss / len(train_loader)
    print("Average Train Loss:", round(avg_train_loss, 4))

    # ===============================
    # VALIDATION
    # ===============================
    model.eval()
    total_psnr = 0

    with torch.no_grad():
        for ldct, ndct in val_loader:
            ldct = ldct.to(device)
            ndct = ndct.to(device)

            output = model(ldct)

            mse = mse_loss(output, ndct)
            psnr = 10 * torch.log10(1.0 / mse)
            total_psnr += psnr.item()

    avg_psnr = total_psnr / len(val_loader)
    print("Validation PSNR:", round(avg_psnr, 4))

    # ===============================
    # SAVE BEST MODEL
    # ===============================
    if avg_psnr > best_val_psnr:
        best_val_psnr = avg_psnr
        torch.save(model.state_dict(), MODEL_PATH)
        print("Best model saved!")

print("\nTraining Completed Successfully.")


