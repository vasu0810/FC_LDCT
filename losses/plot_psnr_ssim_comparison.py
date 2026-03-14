import matplotlib.pyplot as plt
import numpy as np

# Model names
models = ["LDCT", "UNet", "Proposed"]

psnr_values = [25.20, 29.80, 30.30]
ssim_values = [0.71, 0.86, 0.89]

x = np.arange(len(models))
width = 0.35

fig, ax1 = plt.subplots(figsize=(8,6))

# PSNR Bars
bars1 = ax1.bar(x - width/2, psnr_values, width, label="PSNR (dB)")
ax1.set_ylabel("PSNR (dB)")
ax1.set_ylim(20, 35)

# Create second y-axis
ax2 = ax1.twinx()
bars2 = ax2.bar(x + width/2, ssim_values, width, label="SSIM")
ax2.set_ylabel("SSIM")
ax2.set_ylim(0, 1.0)

plt.xticks(x, models)
plt.title("PSNR and SSIM Comparison")

# Add value labels
for i in range(len(psnr_values)):
    ax1.text(x[i] - width/2, psnr_values[i] + 0.3,
             f"{psnr_values[i]:.2f}", ha='center')

for i in range(len(ssim_values)):
    ax2.text(x[i] + width/2, ssim_values[i] + 0.02,
             f"{ssim_values[i]:.2f}", ha='center')

fig.tight_layout()
plt.savefig("Fig_1_PSNR_SSIM_DualAxis.png", dpi=300)
plt.show()
