import torch

def ssim_loss(pred, target):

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

    return 1 - ssim
