import matplotlib.pyplot as plt
import numpy as np

# ==============================
# YOUR ACTUAL TEST VALUES
# ==============================

models = ['LDCT', 'UNet (Baseline)', 'FC-UNet (Proposed)']

# PSNR values (dB)
psnr_values = [25.20, 31.0297, 31.6454]

# SSIM values
ssim_values = [0.7100, 0.7442, 0.7819]

# ==============================
# SCIENTIFIC COLOR PALETTE
# ==============================

colors = ['#7f7f7f', '#4c72b0', '#1f3b73']  
# Gray, light blue, dark blue

bar_width = 0.4   # Slim bars

# ==============================
# PSNR BAR CHART
# ==============================

plt.figure(figsize=(7, 5))

bars = plt.bar(models, psnr_values, 
               color=colors, 
               width=bar_width)

plt.ylabel('PSNR (dB)', fontsize=12)
plt.title('PSNR Comparison on Test Set', fontsize=14)
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)

# Remove grid for IEEE clean style
plt.grid(False)

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height + 0.1,
             f'{height:.2f}',
             ha='center',
             fontsize=10)

plt.tight_layout()
plt.savefig("PSNR_Comparison_IEEE.png", dpi=300)
plt.show()


# ==============================
# SSIM BAR CHART
# ==============================

plt.figure(figsize=(7, 5))

bars = plt.bar(models, ssim_values, 
               color=colors, 
               width=bar_width)

plt.ylabel('SSIM', fontsize=12)
plt.title('SSIM Comparison on Test Set', fontsize=14)
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)

plt.ylim(0.65, 0.82)  # Zoom for clarity
plt.grid(False)

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height + 0.002,
             f'{height:.4f}',
             ha='center',
             fontsize=10)

plt.tight_layout()
plt.savefig("SSIM_Comparison_IEEE.png", dpi=300)
plt.show()
