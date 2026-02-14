"""
=============================================================================
Binary Image Classification: Casting Product Defect Detection
=============================================================================
Uses a pretrained ResNet18 (transfer learning) to classify casting product
images as 'Defective' or 'OK'.

Dataset: Casting product inspection dataset
    - train/def_front  : Defective product images
    - train/ok_front   : OK product images
    - test/def_front   : Defective product images (test)
    - test/ok_front    : OK product images (test)
=============================================================================
"""

import sys
sys.path.insert(0, r"C:\pylibs")

import os
import copy
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR    = os.getcwd()
DATA_DIR    = os.path.join(BASE_DIR, "archive", "casting_data", "casting_data")
TRAIN_DIR   = os.path.join(DATA_DIR, "train")
TEST_DIR    = os.path.join(DATA_DIR, "test")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")

NUM_EPOCHS  = 10
BATCH_SIZE  = 32
LEARNING_RATE = 0.001
IMAGE_SIZE  = 224          # ResNet expected input size
NUM_CLASSES = 2
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("  Casting Product Defect Detection - Transfer Learning (ResNet18)")
print("=" * 65)
print(f"  Device       : {DEVICE}")
print(f"  Train dir    : {TRAIN_DIR}")
print(f"  Test dir     : {TEST_DIR}")
print(f"  Epochs       : {NUM_EPOCHS}")
print(f"  Batch size   : {BATCH_SIZE}")
print(f"  Learning rate: {LEARNING_RATE}")
print("=" * 65)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Data Transforms & Loaders
# ─────────────────────────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],   # ImageNet stats
                         std=[0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transform)
test_dataset  = datasets.ImageFolder(root=TEST_DIR,  transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=False)

class_names = train_dataset.classes        # ['def_front', 'ok_front']
LABEL_MAP   = {0: "Defective", 1: "OK"}   # human-friendly names

print(f"\n  Classes         : {class_names}")
print(f"  Training images : {len(train_dataset)}")
print(f"  Test images     : {len(test_dataset)}")
print(f"  Label mapping   : {LABEL_MAP}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Visualise a sample batch
# ─────────────────────────────────────────────────────────────────────────────
def imshow_grid(images, labels, title, save_path):
    """Show a grid of images with labels and save to file."""
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle(title, fontsize=16, fontweight="bold")
    for idx, ax in enumerate(axes.flat):
        if idx >= len(images):
            ax.axis("off")
            continue
        img = images[idx].numpy().transpose((1, 2, 0))
        img = std * img + mean          # un-normalise
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.set_title(LABEL_MAP[labels[idx].item()],
                     color="red" if labels[idx].item() == 0 else "green",
                     fontsize=13, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [OK] Saved: {save_path}")

sample_imgs, sample_lbls = next(iter(train_loader))
imshow_grid(sample_imgs[:8], sample_lbls[:8],
            "Sample Training Images", os.path.join(OUTPUT_DIR, "sample_batch.png"))

# ─────────────────────────────────────────────────────────────────────────────
# 3. Build the Model — Pretrained ResNet18 (Transfer Learning)
# ─────────────────────────────────────────────────────────────────────────────
print("\n> Loading pretrained ResNet18 ...")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Freeze all layers except the final fully-connected layer
for param in model.parameters():
    param.requires_grad = False

# Replace the classifier head for binary classification
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(num_features, NUM_CLASSES),
)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.1)

print(f"  Model classifier: Linear({num_features} -> {NUM_CLASSES}) with Dropout(0.4)")
print(f"  Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
total_params = sum(p.numel() for p in model.parameters())
print(f"  Total params    : {total_params:,}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Training Loop
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return running_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return running_loss / total, correct / total, all_preds, all_labels


print("> Starting training ...\n")
print(f"  {'Epoch':>5}  {'Train Loss':>10}  {'Train Acc':>10}  {'Test Loss':>10}  {'Test Acc':>10}  {'Time':>6}")
print("  " + "-" * 60)

history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
best_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())

for epoch in range(1, NUM_EPOCHS + 1):
    t0 = time.time()
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
    test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion)
    scheduler.step()
    elapsed = time.time() - t0

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["test_loss"].append(test_loss)
    history["test_acc"].append(test_acc)

    marker = " *" if test_acc > best_acc else ""
    print(f"  {epoch:>5d}  {train_loss:>10.4f}  {train_acc:>9.2%}  "
          f"{test_loss:>10.4f}  {test_acc:>9.2%}  {elapsed:>5.1f}s{marker}")

    if test_acc > best_acc:
        best_acc = test_acc
        best_model_wts = copy.deepcopy(model.state_dict())

print(f"\n  [OK] Best test accuracy: {best_acc:.2%}")

# Restore best weights
model.load_state_dict(best_model_wts)
MODEL_PATH = os.path.join(OUTPUT_DIR, "best_resnet18_defect_detector.pth")
torch.save(model.state_dict(), MODEL_PATH)
print(f"  [OK] Model saved to: {MODEL_PATH}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Plot Training History
# ─────────────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
epochs_range = range(1, NUM_EPOCHS + 1)

# Loss
ax1.plot(epochs_range, history["train_loss"], "o-", label="Train Loss", color="#6366f1")
ax1.plot(epochs_range, history["test_loss"],  "s-", label="Test Loss",  color="#f43f5e")
ax1.set_title("Loss over Epochs", fontsize=14, fontweight="bold")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(alpha=0.3)

# Accuracy
ax2.plot(epochs_range, [a * 100 for a in history["train_acc"]], "o-",
         label="Train Accuracy", color="#6366f1")
ax2.plot(epochs_range, [a * 100 for a in history["test_acc"]],  "s-",
         label="Test Accuracy",  color="#f43f5e")
ax2.set_title("Accuracy over Epochs", fontsize=14, fontweight="bold")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
history_path = os.path.join(OUTPUT_DIR, "training_history.png")
plt.savefig(history_path, dpi=150)
plt.close()
print(f"  [OK] Saved: {history_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Confusion Matrix & Classification Report
# ─────────────────────────────────────────────────────────────────────────────
from sklearn.metrics import (confusion_matrix, classification_report,
                             precision_score, recall_score, f1_score)

_, final_acc, all_preds, all_labels = evaluate(model, test_loader, criterion)

cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Defective", "OK"],
            yticklabels=["Defective", "OK"], ax=ax,
            annot_kws={"size": 16})
ax.set_xlabel("Predicted", fontsize=13)
ax.set_ylabel("Actual", fontsize=13)
ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold")
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"  [OK] Saved: {cm_path}")

print("\n" + "=" * 65)
print("  CLASSIFICATION REPORT")
print("=" * 65)
report = classification_report(all_labels, all_preds,
                               target_names=["Defective", "OK"])
print(report)

precision = precision_score(all_labels, all_preds, average="binary")
recall    = recall_score(all_labels, all_preds, average="binary")
f1        = f1_score(all_labels, all_preds, average="binary")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"  Accuracy  : {final_acc:.2%}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Visualise Sample Predictions
# ─────────────────────────────────────────────────────────────────────────────
def show_predictions(model, loader, save_path, n=8):
    """Display predictions on test images."""
    model.eval()
    images, labels = next(iter(loader))
    images_dev = images.to(DEVICE)
    with torch.no_grad():
        outputs = model(images_dev)
        probs   = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Sample Test Predictions", fontsize=16, fontweight="bold")

    for idx, ax in enumerate(axes.flat):
        if idx >= n or idx >= len(images):
            ax.axis("off")
            continue
        img = images[idx].numpy().transpose((1, 2, 0))
        img = std * img + mean
        img = np.clip(img, 0, 1)
        ax.imshow(img)

        pred_label = LABEL_MAP[preds[idx].item()]
        true_label = LABEL_MAP[labels[idx].item()]
        confidence = probs[idx][preds[idx].item()].item() * 100
        correct    = preds[idx].item() == labels[idx].item()

        title_color = "green" if correct else "red"
        ax.set_title(f"Pred: {pred_label} ({confidence:.1f}%)\nTrue: {true_label}",
                     color=title_color, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [OK] Saved: {save_path}")

show_predictions(model, test_loader,
                 os.path.join(OUTPUT_DIR, "sample_predictions.png"))

# ─────────────────────────────────────────────────────────────────────────────
# 8. Single-Image Prediction Utility
# ─────────────────────────────────────────────────────────────────────────────
from PIL import Image

def predict_single_image(image_path, model, transform, device=DEVICE):
    """Predict whether a single image is Defective or OK."""
    model.eval()
    img = Image.open(image_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_t)
        prob   = torch.softmax(output, dim=1)
        _, pred = torch.max(output, 1)
    label = LABEL_MAP[pred.item()]
    confidence = prob[0][pred.item()].item() * 100
    return label, confidence


# Demo: predict on a test image
sample_test_img = os.path.join(TEST_DIR, "def_front",
                               os.listdir(os.path.join(TEST_DIR, "def_front"))[0])
label, conf = predict_single_image(sample_test_img, model, test_transform)
print(f"\n  > Demo prediction on: {os.path.basename(sample_test_img)}")
print(f"    Result: {label} (Confidence: {conf:.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  [OK] ALL DONE - Outputs saved to:", OUTPUT_DIR)
print("=" * 65)
