import matplotlib.pyplot as plt

# Model names
models = ['LDCT', 'UNet (Baseline)', 'FC-UNet (Proposed)']

# PSNR values (use your real results)
psnr_values = [25.20, 31.0297, 31.6454]

plt.figure(figsize=(7, 5))

# Slim blue bars
bars = plt.bar(models, psnr_values, width=0.4, color='gray')

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height + 0.1,
             f'{height:.2f}',
             ha='center',
             fontsize=11)

plt.ylabel('PSNR (dB)', fontsize=12)
plt.title('PSNR Comparison on Test Set', fontsize=14)

plt.ylim(24, 33)
plt.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.show()
