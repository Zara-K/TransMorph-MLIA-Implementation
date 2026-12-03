
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = Path("datasets/brain_mri")

train = np.load(DATA_DIR / "brain_train_image_final.npy")
registration = np.load(
    DATA_DIR / "brain_test_image_for_registration.npy"
)
labels = np.load(
    DATA_DIR / "brain_test_label_for_registration.npy"
)

print("Training:", train.shape)
print("Registration:", registration.shape)
print("Registration labels:", labels.shape)

fig, axes = plt.subplots(2, 3, figsize=(11, 7))

axes[0, 0].imshow(train[0, 0], cmap="gray")
axes[0, 0].set_title("Training: Channel 0")

axes[0, 1].imshow(train[0, 1], cmap="gray")
axes[0, 1].set_title("Training: Channel 1")

axes[0, 2].axis("off")

axes[1, 0].imshow(registration[0, 0], cmap="gray")
axes[1, 0].set_title("Registration: Channel 0")

axes[1, 1].imshow(registration[0, 1], cmap="gray")
axes[1, 1].set_title("Registration: Channel 1")

axes[1, 2].imshow(labels[0, 0], cmap="viridis",
                  interpolation="nearest")
axes[1, 2].set_title("Registration: Channel 0 Labels")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.show()