import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset
from huggingface_hub import HfApi
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ==============================================================================
# LEARNING OUTCOME 1: Locate a Public Dataset & Model Repository (Hugging Face)
# ==============================================================================
print("=" * 70)
print("1. HUGGING FACE HUB: DATASET & MODEL CARD INSPECTION")
print("=" * 70)

api = HfApi()

# Inspect public CIFAR-10 dataset metadata
dataset_info = api.dataset_info("uoft-cs/cifar10")
print(f"Dataset ID      : {dataset_info.id}")
print(f"Dataset Tags    : {dataset_info.tags[:5]}")

# Inspect a public vision model repository & card metadata
model_info = api.model_info("google/vit-base-patch16-224")
print(f"Model Repo ID   : {model_info.id}")
print(f"Pipeline Tag    : {model_info.pipeline_tag}")
print(f"Library         : {model_info.library_name}")
if model_info.card_data:
    print(f"License         : {model_info.card_data.license}")
    print(f"Datasets Used   : {model_info.card_data.datasets}\n")


# ==============================================================================
# LEARNING OUTCOME 2: Single-Channel Convolution & Max-Pooling in NumPy
# ==============================================================================
print("=" * 70)
print("2. NUMPY SINGLE-CHANNEL CONVOLUTION & MAX-POOLING VERIFICATION")
print("=" * 70)

def conv2d_numpy(image, kernel, stride=1, padding=0):
    """Performs 2D single-channel cross-correlation/convolution using NumPy."""
    if padding > 0:
        image_padded = np.pad(image, pad_width=padding, mode='constant', constant_values=0)
    else:
        image_padded = image

    H, W = image_padded.shape
    kH, kW = kernel.shape

    out_H = (H - kH) // stride + 1
    out_W = (W - kW) // stride + 1
    output = np.zeros((out_H, out_W), dtype=np.float32)

    for i in range(out_H):
        for j in range(out_W):
            region = image_padded[i * stride : i * stride + kH, j * stride : j * stride + kW]
            output[i, j] = np.sum(region * kernel)

    return output


def maxpool2d_numpy(feature_map, pool_size=2, stride=2):
    """Performs 2D single-channel max-pooling using NumPy."""
    H, W = feature_map.shape
    out_H = (H - pool_size) // stride + 1
    out_W = (W - pool_size) // stride + 1
    output = np.zeros((out_H, out_W), dtype=np.float32)

    for i in range(out_H):
        for j in range(out_W):
            region = feature_map[i * stride : i * stride + pool_size, j * stride : j * stride + pool_size]
            output[i, j] = np.max(region)

    return output


# Verify with a small 5x5 matrix and 3x3 edge-detection kernel
sample_matrix = np.array([
    [1, 2, 0, 1, 3],
    [4, 1, 2, 0, 1],
    [0, 3, 1, 2, 2],
    [2, 1, 4, 1, 0],
    [1, 0, 2, 3, 1]
], dtype=np.float32)

sample_kernel = np.array([
    [ 1,  0, -1],
    [ 1,  0, -1],
    [ 1,  0, -1]
], dtype=np.float32)

conv_out = conv2d_numpy(sample_matrix, sample_kernel, stride=1, padding=0)
pool_out = maxpool2d_numpy(conv_out, pool_size=2, stride=1)

print("Input Matrix (5x5):\n", sample_matrix)
print("\nConvolution Output (3x3, stride=1, padding=0):\n", conv_out)
print("\nMax-Pooling Output (2x2, pool_size=2, stride=1):\n", pool_out, "\n")


# ==============================================================================
# LEARNING OUTCOME 3: Predict Output Dimensions (Kernel Size, Stride, Padding)
# ==============================================================================
print("=" * 70)
print("3. OUTPUT DIMENSION FORMULA & HYPERPARAMETER EFFECTS")
print("=" * 70)

def compute_output_dim(input_size, kernel_size, stride, padding):
    """Computes H_out = floor((H_in + 2*P - K) / S) + 1."""
    return (input_size + 2 * padding - kernel_size) // stride + 1

configs = [
    {"H_in": 32, "K": 3, "S": 1, "P": 0, "desc": "Valid padding (shrinks by K-1)"},
    {"H_in": 32, "K": 3, "S": 1, "P": 1, "desc": "Same padding (preserves 32x32)"},
    {"H_in": 32, "K": 5, "S": 2, "P": 2, "desc": "Strided conv (downsamples by 2x)"},
    {"H_in": 32, "K": 2, "S": 2, "P": 0, "desc": "Standard 2x2 MaxPool (halves dims)"},
]

print(f"{'Input':<7} {'Kernel':<8} {'Stride':<8} {'Pad':<6} {'Predicted Out':<15} {'Effect'}")
print("-" * 75)
for cfg in configs:
    out_dim = compute_output_dim(cfg["H_in"], cfg["K"], cfg["S"], cfg["P"])
    print(f"{cfg['H_in']}x{cfg['H_in']:<4} {cfg['K']}x{cfg['K']:<6} {cfg['S']:<8} {cfg['P']:<6} {out_dim}x{out_dim:<12} {cfg['desc']}")
print()


# ==============================================================================
# LEARNING OUTCOME 4: Convert RGB Images to Tensors & Prepare Subsets
# ==============================================================================
print("=" * 70)
print("4. LOADING CIFAR-10 & CREATING TRAIN / VAL / TEST TENSOR SUBSETS")
print("=" * 70)

# Load CIFAR-10 from Hugging Face
dataset = load_dataset("uoft-cs/cifar10")
class_names = dataset["train"].features["label"].names

def pil_batch_to_tensors(hf_split, indices):
    """Converts PIL RGB images (H, W, C) in [0, 255] to normalized PyTorch tensors (N, C, H, W)."""
    subset = hf_split.select(indices)
    # Convert PIL images to numpy array of shape (N, 32, 32, 3) and normalize to [0, 1]
    images_np = np.stack([np.array(img, dtype=np.float32) / 255.0 for img in subset["img"]])
    # Transpose from (N, H, W, C) to PyTorch format (N, C, H, W)
    images_tensor = torch.tensor(images_np).permute(0, 3, 1, 2)
    labels_tensor = torch.tensor(subset["label"], dtype=torch.long)
    return images_tensor, labels_tensor

# Subsets required: 10,000 train, 2,000 validation, 2,000 test
train_indices = list(range(0, 10000))
val_indices   = list(range(10000, 12000))
test_indices  = list(range(0, 2000))

X_train, y_train = pil_batch_to_tensors(dataset["train"], train_indices)
X_val, y_val     = pil_batch_to_tensors(dataset["train"], val_indices)
X_test, y_test   = pil_batch_to_tensors(dataset["test"], test_indices)

print(f"Train Tensor Shape : {X_train.shape} | Labels: {y_train.shape}")
print(f"Val Tensor Shape   : {X_val.shape}   | Labels: {y_val.shape}")
print(f"Test Tensor Shape  : {X_test.shape}  | Labels: {y_test.shape}\n")

batch_size = 64
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)


# ==============================================================================
# LEARNING OUTCOME 5: Build, Train & Evaluate Basic CNN on CIFAR-10
# ==============================================================================
print("=" * 70)
print("5. TRAINING & EVALUATING BASIC CNN ON CIFAR-10")
print("=" * 70)

class BasicCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 3x32x32 -> 32x16x16
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: 32x16x16 -> 64x8x8
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: 64x8x8 -> 128x4x4
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = BasicCNN(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

epochs = 12
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

for epoch in range(1, epochs + 1):
    # --- Training Phase ---
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = correct / total

    # --- Validation Phase ---
    model.eval()
    val_running_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_running_loss / val_total
    val_acc = val_correct / val_total

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    print(f"Epoch [{epoch:02d}/{epochs:02d}] | "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")

# --- Final Test Evaluation ---
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
test_acc = np.mean(all_preds == all_labels)
print(f"\nFinal Test Accuracy (2,000 test images): {test_acc * 100:.2f}%")

# ==============================================================================
# PLOTTING: Learning Curves, Confusion Matrix & Example Predictions
# ==============================================================================

# 1. Learning Curves (Loss & Accuracy)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
epochs_range = range(1, epochs + 1)

axes[0].plot(epochs_range, history["train_loss"], label="Train Loss", marker="o")
axes[0].plot(epochs_range, history["val_loss"], label="Val Loss", marker="s")
axes[0].set_title("Training vs. Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(epochs_range, [a * 100 for a in history["train_acc"]], label="Train Accuracy", marker="o")
axes[1].plot(epochs_range, [a * 100 for a in history["val_acc"]], label="Val Accuracy", marker="s")
axes[1].set_title("Training vs. Validation Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150)
plt.show()

# 2. Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(9, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
plt.title("CIFAR-10 Test Set Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# 3. Example Predictions Grid
fig, axes = plt.subplots(2, 5, figsize=(13, 5))
sample_idxs = np.random.choice(len(X_test), size=10, replace=False)

for ax, idx in zip(axes.flat, sample_idxs):
    # Convert tensor (C, H, W) back to (H, W, C) for matplotlib
    img_np = X_test[idx].permute(1, 2, 0).numpy()
    true_label = class_names[all_labels[idx]]
    pred_label = class_names[all_preds[idx]]
    color = "green" if true_label == pred_label else "red"

    ax.imshow(img_np)
    ax.set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=9)
    ax.axis("off")

plt.suptitle("Sample Test Predictions (Green = Correct, Red = Incorrect)", fontsize=12)
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150)
plt.show()
