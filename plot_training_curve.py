import numpy as np
import matplotlib.pyplot as plt

train_losses = np.load("train_losses.npy")
val_psnr = np.load("val_psnr.npy")

epochs = range(1, len(train_losses)+1)

plt.figure(figsize=(8,5))

plt.plot(epochs, train_losses, marker='o', label="Training Loss")
plt.plot(epochs, val_psnr, marker='s', label="Validation PSNR")

plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Training Curve of FC-UNet Model")
plt.legend()
plt.grid(True)

plt.savefig("training_curve.png", dpi=300)
plt.show()