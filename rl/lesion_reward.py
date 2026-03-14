import torch
import torch.nn.functional as F
import math

# ---------------------------
# PSNR
# ---------------------------
def compute_psnr(pred, target):
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return torch.tensor(100.0)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


# ---------------------------
# Simple SSIM (basic version)
# ---------------------------
def compute_ssim(pred, target):
    mu_x = pred.mean()
    mu_y = target.mean()
    sigma_x = pred.var()
    sigma_y = target.var()
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean()

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
           ((mu_x ** 2 + mu_y ** 2 + C1) *
            (sigma_x + sigma_y + C2))

    return ssim


# ---------------------------
# Lesion MAE
# ---------------------------
def lesion_mae(pred, target, mask):
    diff = torch.abs(pred - target)
    masked_diff = diff * mask
    return masked_diff.sum() / (mask.sum() + 1e-8)


# ---------------------------
# Lesion Texture STD
# ---------------------------
def lesion_texture_std(img, mask):
    lesion_pixels = img * mask
    mean = lesion_pixels.sum() / (mask.sum() + 1e-8)
    variance = ((lesion_pixels - mean) ** 2 * mask).sum() / (mask.sum() + 1e-8)
    return torch.sqrt(variance + 1e-8)


def texture_difference(pred, target, mask):
    std_pred = lesion_texture_std(pred, mask)
    std_target = lesion_texture_std(target, mask)
    return torch.abs(std_pred - std_target)


# ---------------------------
# FINAL LESION-BASED REWARD
# ---------------------------
def compute_reward(pred, target, mask):

    psnr_value = compute_psnr(pred, target)
    ssim_value = compute_ssim(pred, target)

    l_mae = lesion_mae(pred, target, mask)
    l_texture = texture_difference(pred, target, mask)

    global_reward = 0.4 * psnr_value + 0.3 * ssim_value
    lesion_reward = -0.2 * l_mae - 0.1 * l_texture

    total_reward = global_reward + 2.0 * lesion_reward

    return total_reward
