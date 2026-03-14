import os
import numpy as np
import torch
from torch.utils.data import Dataset
import pydicom


class DICOMDataset(Dataset):
    def __init__(self, root_dir, patient_list):
        self.samples = []

        for patient in patient_list:
            ldct_dir = os.path.join(root_dir, patient, "ldct")
            ndct_dir = os.path.join(root_dir, patient, "ndct")

            ldct_files = sorted(os.listdir(ldct_dir))
            ndct_files = sorted(os.listdir(ndct_dir))

            for l, n in zip(ldct_files, ndct_files):
                self.samples.append((
                    os.path.join(ldct_dir, l),
                    os.path.join(ndct_dir, n)
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ldct_path, ndct_path = self.samples[idx]

        ldct = pydicom.dcmread(ldct_path).pixel_array.astype(np.float32)
        ndct = pydicom.dcmread(ndct_path).pixel_array.astype(np.float32)

        # Normalize
        ldct = (ldct - ldct.min()) / (ldct.max() - ldct.min() + 1e-8)
        ndct = (ndct - ndct.min()) / (ndct.max() - ndct.min() + 1e-8)

        ldct = torch.tensor(ldct).unsqueeze(0)
        ndct = torch.tensor(ndct).unsqueeze(0)

        return ldct, ndct


def create_splits(root_dir, train_ratio=0.7, val_ratio=0.15):
    patients = sorted(os.listdir(root_dir))

    total = len(patients)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))

    train_patients = patients[:train_end]
    val_patients = patients[train_end:val_end]
    test_patients = patients[val_end:]

    return train_patients, val_patients, test_patients
