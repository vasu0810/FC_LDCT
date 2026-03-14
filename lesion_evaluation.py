import torch
from torch.utils.data import DataLoader
from models.unet_model import UNet
from data.dicom_dataset import DICOMDataset, create_splits
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

MODEL_PATH = "best_model.pth"
ldct_dir = "dataset"

train_files, val_files, test_files = create_splits(ldct_dir)

test_dataset = DICOMDataset(ldct_dir, test_files)
test_loader = DataLoader(test_dataset, batch_size=1)

print("Test patients:", test_files)

model = UNet().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

total_mae = 0
total_texture_std = 0

with torch.no_grad():
    for ldct, ndct in test_loader:
        ldct = ldct.to(device)
        ndct = ndct.to(device)

        output = model(ldct)

        mae = torch.mean(torch.abs(output - ndct))
        total_mae += mae.item()

        texture_std = torch.std(output - ndct)
        total_texture_std += texture_std.item()

avg_mae = total_mae / len(test_loader)
avg_texture = total_texture_std / len(test_loader)

print("\n===== LESION EVALUATION =====")
print("Lesion MAE:", round(avg_mae, 4))
print("Lesion Texture STD:", round(avg_texture, 4))
