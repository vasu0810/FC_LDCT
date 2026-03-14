import torch
import torch.nn as nn
import torchvision.models as models

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()

        vgg = models.vgg16(pretrained=True).features[:16]
        for param in vgg.parameters():
            param.requires_grad = False

        self.vgg = vgg

    def forward(self, pred, target):

        # Repeat grayscale to 3 channels
        pred = pred.repeat(1,3,1,1)
        target = target.repeat(1,3,1,1)

        f_pred = self.vgg(pred)
        f_target = self.vgg(target)

        return torch.mean(torch.abs(f_pred - f_target))
