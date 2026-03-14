import torch
import matplotlib.pyplot as plt
import numpy as np

train_losses = []

num_epochs = 10

for epoch in range(num_epochs):

    running_loss = 0.0

    for data in train_loader:

        inputs, targets = data
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    train_losses.append(epoch_loss)

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")


# ==========================
# Plot Training Loss Graph
# ==========================

plt.figure(figsize=(8,5))

plt.plot(range(1, num_epochs+1), train_losses, marker='o')

plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)

plt.savefig("training_loss_curve.png", dpi=300)

plt.show()