import matplotlib.pyplot as plt
import numpy as np

models = ["Baseline UNet", "Proposed (UNet + SSIM)"]
psnr_means = [31.0297, 31.6454]
psnr_std = [1.7488, 1.8706]

x = np.arange(len(models))

plt.figure(figsize=(6,5))

bars = plt.bar(x, psnr_means, yerr=psnr_std, capsize=6)

plt.xticks(x, models, fontsize=11)
plt.ylabel("PSNR (dB)", fontsize=12)
plt.title("PSNR Comparison", fontsize=13)

plt.ylim(29, 34)  # tighter range for clarity

plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("psnr_comparison_ieee.png", dpi=300)
plt.show()
