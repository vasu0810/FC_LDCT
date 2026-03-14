import torch
import torch.nn.functional as F

def frequency_loss(pred, target):
    pred_fft = torch.fft.fft2(pred.float())
    target_fft = torch.fft.fft2(target.float())

    pred_mag = torch.abs(pred_fft)
    target_mag = torch.abs(target_fft)

    return F.l1_loss(pred_mag, target_mag)
