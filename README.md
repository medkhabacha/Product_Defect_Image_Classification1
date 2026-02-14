# Casting Product Defect Detection

A binary image classification system that detects whether a casting product is **Defective** or **OK** using transfer learning with a pretrained **ResNet18** CNN.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Outputs](#outputs)
- [How It Works](#how-it-works)
- [Single Image Prediction](#single-image-prediction)

---

## Overview

This project implements a **binary image classifier** to perform quality inspection on casting products. It leverages **transfer learning** from a pretrained ResNet18 model (trained on ImageNet) and fine-tunes the final classification layer for the defect detection task.

**Key Features:**
- Pretrained ResNet18 backbone with frozen feature extraction layers
- Data augmentation (random flip, rotation, color jitter) for robust training
- Automatic training/test evaluation with metrics logging
- Confusion matrix and classification report generation
- Visual sample predictions with confidence scores
- Single-image prediction utility function
- All plots and the trained model saved to `outputs/`

---

## Dataset

The project uses the **Casting Product Inspection** dataset, organized in the standard ImageFolder format:

```
archive/
  casting_data/
    casting_data/
      train/
        def_front/      # ~3,758 defective product images
        ok_front/       # ~2,875 OK product images
      test/
        def_front/      # ~453 defective product images
        ok_front/       # ~262 OK product images
  casting_512x512/      # Same images at 512x512 resolution
```

- **Image format:** JPEG, grayscale casting product images
- **Classes:** 2 (Defective, OK)
- **Total training images:** ~6,633
- **Total test images:** ~715

---

## Model Architecture

| Component             | Details                                      |
|-----------------------|----------------------------------------------|
| **Backbone**          | ResNet18 (pretrained on ImageNet)             |
| **Feature Extraction**| All convolutional layers frozen               |
| **Classifier Head**   | Dropout(0.4) → Linear(512 → 2)               |
| **Loss Function**     | CrossEntropyLoss                              |
| **Optimizer**         | Adam (lr=0.001)                               |
| **LR Scheduler**      | StepLR (step_size=4, gamma=0.1)               |
| **Input Size**        | 224 × 224 × 3 (RGB)                          |
| **Total Parameters**  | ~11.18M (only 1,026 trainable)               |

---

## Project Structure

```
Product_Defect_Image_Classification/
│
├── archive/                    # Dataset directory
│   ├── casting_data/
│   │   └── casting_data/
│   │       ├── train/
│   │       │   ├── def_front/  # Defective training images
│   │       │   └── ok_front/   # OK training images
│   │       └── test/
│   │           ├── def_front/  # Defective test images
│   │           └── ok_front/   # OK test images
│   └── casting_512x512/
│
├── outputs/                    # Generated outputs (after training)
│   ├── best_resnet18_defect_detector.pth   # Saved model weights
│   ├── sample_batch.png                     # Sample training images
│   ├── training_history.png                 # Loss & accuracy curves
│   ├── confusion_matrix.png                 # Confusion matrix heatmap
│   └── sample_predictions.png               # Test predictions with confidence
│
├── train_model.py              # Main training & evaluation script
└── README.md                   # This file
```

---

## Requirements

- Python 3.10+
- PyTorch
- TorchVision
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow

---

## Installation

1. **Clone or download** this project.

2. **Install dependencies:**

   ```bash
   # Install PyTorch (CPU version)
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

   # Install other dependencies
   pip install numpy matplotlib seaborn scikit-learn Pillow
   ```

   > For GPU support, visit [pytorch.org](https://pytorch.org/get-started/locally/) and select the appropriate CUDA version.

3. **Ensure the dataset** is in the `archive/` directory (see [Dataset](#dataset) for the expected structure).

---

## Usage

### Train the Model

Navigate to the project directory and run:

```bash
cd Product_Defect_Image_Classification
python train_model.py
```

The script will:
1. Load and augment the training data
2. Save a sample batch visualization
3. Load a pretrained ResNet18 and replace its classifier head
4. Train for 10 epochs, logging loss and accuracy each epoch
5. Save the best model weights based on test accuracy
6. Generate training history plots (loss & accuracy curves)
7. Produce a confusion matrix and classification report
8. Visualize sample test predictions with confidence scores
9. Run a demo single-image prediction

### Expected Console Output

```
=================================================================
  Casting Product Defect Detection - Transfer Learning (ResNet18)
=================================================================
  Device       : cpu
  Epochs       : 10
  Batch size   : 32
  Learning rate: 0.001
=================================================================

  Classes         : ['def_front', 'ok_front']
  Training images : 6633
  Test images     : 715

> Starting training ...

  Epoch  Train Loss   Train Acc   Test Loss    Test Acc    Time
  ------------------------------------------------------------
      1      0.5058     74.58%      0.3433     86.71%  323.7s *
      2      0.3846     82.57%      0.2277     93.43%  128.3s *
      3      0.3533     83.81%      0.2108     93.71%  223.3s *
      ...
```

---

## Results

After just 3 epochs of training on CPU, the model achieved:

| Metric        | Value    |
|---------------|----------|
| **Test Accuracy** | **93.71%** |
| Train Accuracy  | 83.81%   |
| Test Loss       | 0.2108   |

> Full 10-epoch training is expected to push accuracy above **95%**.

---

## Outputs

After training completes, the following files are generated in the `outputs/` directory:

| File                                | Description                              |
|-------------------------------------|------------------------------------------|
| `best_resnet18_defect_detector.pth` | Best model weights (PyTorch state dict)  |
| `sample_batch.png`                  | Grid of 8 sample training images         |
| `training_history.png`              | Loss and accuracy curves over epochs     |
| `confusion_matrix.png`              | Heatmap of the confusion matrix          |
| `sample_predictions.png`            | Test images with predicted vs true labels|

---

## How It Works

### 1. Data Preprocessing & Augmentation

- **Training:** Images are resized to 224x224, then augmented with random horizontal flips, rotation (±15°), and color jitter. Normalized using ImageNet statistics.
- **Testing:** Images are resized to 224x224 and normalized (no augmentation).

### 2. Transfer Learning

- The **ResNet18** model pretrained on ImageNet is loaded.
- All convolutional/feature-extraction layers are **frozen** (gradients disabled).
- Only the **final fully-connected layer** is replaced with a new head: `Dropout(0.4) → Linear(512, 2)`.
- This allows the model to reuse powerful learned features while training only ~1,026 parameters for the specific classification task.

### 3. Training

- The model is trained using **CrossEntropyLoss** and **Adam optimizer** with a learning rate of 0.001.
- A **StepLR scheduler** reduces the learning rate by 10x every 4 epochs.
- The model with the **best test accuracy** is saved.

### 4. Evaluation

- A **confusion matrix** visualizes true vs. predicted labels.
- A full **classification report** provides precision, recall, and F1-score per class.

---

## Single Image Prediction

The script includes a `predict_single_image()` utility function that can classify any single image:

```python
from train_model import predict_single_image, test_transform, model

label, confidence = predict_single_image(
    "path/to/your/image.jpeg",
    model,
    test_transform
)
print(f"Prediction: {label} (Confidence: {confidence:.1f}%)")
```

---

## License

This project is for educational and research purposes.
The casting dataset is publicly available on [Kaggle](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product).
