import matplotlib.pyplot as plt

models = ['LDCT', 'UNet', 'Proposed']
psnr_values = [25.2, 29.8, 30.3]

plt.figure()
bars = plt.bar(models, psnr_values)

plt.title("PSNR Comparison")
plt.xlabel("Models")
plt.ylabel("PSNR (dB)")

# Add value labels on top
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}',
             ha='center', va='bottom')

plt.tight_layout()
plt.savefig("psnr_comparison.png", dpi=300)
plt.show()
