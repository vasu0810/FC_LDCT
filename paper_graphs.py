import matplotlib.pyplot as plt
import numpy as np

# =============================
# Final Results (Mean ± Std)
# =============================
models = ["Baseline UNet", "Proposed (UNet + SSIM)"]

psnr_mean = [31.0297, 31.6454]
psnr_std  = [1.7488, 1.8706]

ssim_mean = [0.7442, 0.7816]
ssim_std  = [0.0603, 0.0562]

x = np.arange(len(models))
width = 0.35

# Clean IEEE style
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11
})

fig, ax1 = plt.subplots(figsize=(7,5))

# PSNR bars
bars1 = ax1.bar(x - width/2, psnr_mean, width,
                yerr=psnr_std,
                capsize=5,
                color="#1f77b4",
                label="PSNR (dB)")

ax1.set_ylabel("PSNR (dB)")
ax1.set_ylim(29, 33)
ax1.set_xticks(x)
ax1.set_xticklabels(models)
ax1.grid(axis='y', linestyle='--', alpha=0.4)

# SSIM bars
ax2 = ax1.twinx()
bars2 = ax2.bar(x + width/2, ssim_mean, width,
                yerr=ssim_std,
                capsize=5,
                color="#d62728",
                label="SSIM")

ax2.set_ylabel("SSIM")
ax2.set_ylim(0.70, 0.82)

# Title
plt.title("Quantitative Performance Comparison")

# Add statistical significance star
ax1.text(0.5, 32.8, "*  p < 0.05 (Statistically Significant)",
         ha='center', fontsize=10)

# Legends
ax1.legend(loc="upper left")
ax2.legend(loc="upper right")

plt.tight_layout()
plt.savefig("ieee_final_quantitative.png", dpi=600, bbox_inches='tight')
plt.show()
