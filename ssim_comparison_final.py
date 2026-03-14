import matplotlib.pyplot as plt

# ==============================
# YOUR ACTUAL SSIM VALUES
# ==============================

models = ['LDCT', 'UNet (Baseline)', 'FC-UNet (Proposed)']
ssim_values = [0.7100, 0.7442, 0.7819]

# Scientific muted colors
colors = ['#7f7f7f', '#4c72b0', '#1f3b73']

plt.figure(figsize=(7, 5))

bars = plt.bar(models, ssim_values,
               color=colors,
               width=0.4)  # slim bars

plt.ylabel('SSIM', fontsize=12)
plt.title('SSIM Comparison on Test Set', fontsize=14)

plt.ylim(0.65, 0.82)  # Zoomed for clarity
plt.grid(False)

# Add value labels on top of bars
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
