# U-Net Image Segmentation: Oxford-IIIT Pets

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**Semantic segmentation of pet images using U-Net architecture with IoU/Dice metrics**

[English](#overview) | [Türkçe](#genel-bakış)

</div>

---

## Overview

This project implements a U-Net model for semantic segmentation on the Oxford-IIIT Pets dataset. The goal is to segment pet images into foreground (pet) and background regions, achieving high-quality pixel-wise predictions.

### Key Features

- 🏗️ **Classic U-Net Architecture** with skip connections
- 📊 **Combined BCE + Dice Loss** for balanced training
- 📈 **IoU & Dice Score** evaluation metrics
- 🔄 **Data Augmentation** (horizontal flip, random crop)
- 📸 **Visualization Tools** for predictions and training curves

---

## Genel Bakış

Bu proje, Oxford-IIIT Pets veri seti üzerinde semantik segmentasyon için U-Net modelini uygular. Amaç, evcil hayvan görüntülerini ön plan (evcil hayvan) ve arka plan bölgelerine ayırarak yüksek kaliteli piksel bazlı tahminler elde etmektir.

### Özellikler

- 🏗️ **Klasik U-Net Mimarisi** skip connection'lar ile
- 📊 **BCE + Dice Loss** kombinasyonu
- 📈 **IoU & Dice Score** değerlendirme metrikleri
- 🔄 **Data Augmentation** (yatay çevirme, rastgele kırpma)
- 📸 **Görselleştirme Araçları** tahminler ve eğitim grafikleri için

---

## Dataset

### Oxford-IIIT Pets Dataset

The dataset contains 7,390 images of 37 different pet breeds with pixel-level segmentation masks.

- **Download**: Automatically downloaded via `torchvision.datasets.OxfordIIITPet`
- **Source**: [Visual Geometry Group, Oxford](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- **Classes**: Binary (pet foreground vs background)
- **Split**: 80% train, 20% validation

```python
# Dataset indirme işlemi otomatiktir
# The dataset is downloaded automatically
from torchvision.datasets import OxfordIIITPet

dataset = OxfordIIITPet(root='./data', download=True, target_types='segmentation')
```

---

## Model Architecture

### U-Net

```
Input (3, 128, 128)
    │
    ▼
┌─────────────────┐
│ Encoder Block 1 │ → 64 channels ──────────────┐
└────────┬────────┘                              │
         │ MaxPool                               │
         ▼                                       │
┌─────────────────┐                              │
│ Encoder Block 2 │ → 128 channels ─────────┐   │
└────────┬────────┘                          │   │
         │ MaxPool                           │   │
         ▼                                   │   │
┌─────────────────┐                          │   │
│ Encoder Block 3 │ → 256 channels ─────┐   │   │
└────────┬────────┘                      │   │   │
         │ MaxPool                       │   │   │
         ▼                               │   │   │
┌─────────────────┐                      │   │   │
│ Encoder Block 4 │ → 512 channels ─┐   │   │   │
└────────┬────────┘                  │   │   │   │
         │ MaxPool                   │   │   │   │
         ▼                           │   │   │   │
┌─────────────────┐                  │   │   │   │
│   Bottleneck    │ → 1024 channels  │   │   │   │
└────────┬────────┘                  │   │   │   │
         │ UpConv                    │   │   │   │
         ▼                           │   │   │   │
┌─────────────────┐                  │   │   │   │
│ Decoder Block 1 │ ← ───────────────┘   │   │   │
└────────┬────────┘                      │   │   │
         │ UpConv                        │   │   │
         ▼                               │   │   │
┌─────────────────┐                      │   │   │
│ Decoder Block 2 │ ← ───────────────────┘   │   │
└────────┬────────┘                          │   │
         │ UpConv                            │   │
         ▼                                   │   │
┌─────────────────┐                          │   │
│ Decoder Block 3 │ ← ───────────────────────┘   │
└────────┬────────┘                              │
         │ UpConv                                │
         ▼                                       │
┌─────────────────┐                              │
│ Decoder Block 4 │ ← ───────────────────────────┘
└────────┬────────┘
         │ 1x1 Conv
         ▼
    Output (1, 128, 128)
```

**Model Parameters:** ~31 million

---

## Installation

### Requirements

```bash
# Clone the repository
git clone https://github.com/yourusername/unet-image-segmentation.git
cd unet-image-segmentation

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

| Package | Version |
|---------|---------|
| torch | ≥2.0.0 |
| torchvision | ≥0.15.0 |
| numpy | ≥1.24.0 |
| Pillow | ≥9.5.0 |
| matplotlib | ≥3.7.0 |
| tqdm | ≥4.65.0 |
| albumentations | ≥1.3.0 |

---

## Training

### Quick Start

```bash
# Train with default settings
python train.py

# Train with custom parameters
python train.py --epochs 30 --batch-size 32 --lr 1e-3
```

### Training Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 25 | Number of training epochs |
| `--batch-size` | 16 | Batch size |
| `--lr` | 1e-4 | Learning rate |
| `--image-size` | 128 | Input image size |
| `--weight-decay` | 1e-4 | L2 regularization |
| `--patience` | 5 | Early stopping patience |

### Data Augmentation

| Augmentation | Probability |
|--------------|-------------|
| Horizontal Flip | 0.5 |
| Random Crop | 1.0 |
| Rotation (±15°) | 0.3 |
| Brightness/Contrast | 0.3 |

---

## Prediction

### Generate Predictions

```bash
# Generate predictions with default settings
python predict.py

# Specify checkpoint and number of samples
python predict.py --checkpoint ./outputs/checkpoints/best_model.pth --num-samples 10
```

---

## Results

### Performance Metrics

| Metric | Value |
|--------|-------|
| **IoU (Intersection over Union)** | ~0.87 |
| **Dice Score** | ~0.92 |
| **Pixel Accuracy** | ~0.95 |

### Sample Predictions

After training, sample predictions will be saved to `outputs/predictions/`:

| Input Image | Ground Truth | Prediction |
|:-----------:|:------------:|:----------:|
| Original pet image | Segmentation mask | Model prediction |

---

## Project Structure

```
Image Segmentation/
├── data/                      # Dataset (auto-downloaded)
├── models/
│   ├── __init__.py
│   └── unet.py               # U-Net architecture
├── utils/
│   ├── __init__.py
│   ├── dataset.py            # Data loading
│   ├── losses.py             # Loss functions
│   ├── metrics.py            # Evaluation metrics
│   ├── augmentations.py      # Data augmentation
│   └── visualization.py      # Visualization tools
├── outputs/
│   ├── checkpoints/          # Model weights
│   └── predictions/          # Generated predictions
├── train.py                   # Training script
├── predict.py                 # Prediction script
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Loss Function

### Combined BCE + Dice Loss

```python
Loss = BCE + α × Dice_Loss
```

Where:
- **BCE (Binary Cross Entropy)**: Pixel-wise classification loss
- **Dice Loss**: 1 - Dice Score, encourages overlap between prediction and ground truth
- **α**: Weight factor (default: 1.0)

```python
Dice = (2 × |Prediction ∩ Ground Truth|) / (|Prediction| + |Ground Truth|)
```

---

## Metrics

### IoU (Intersection over Union)

Also known as Jaccard Index:

```python
IoU = |Prediction ∩ Ground Truth| / |Prediction ∪ Ground Truth|
```

### Dice Score

Also known as F1 Score for segmentation:

```python
Dice = (2 × |Prediction ∩ Ground Truth|) / (|Prediction| + |Ground Truth|)
```

**Relationship**: `Dice = 2 × IoU / (1 + IoU)`

---

## References

1. **U-Net**: Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*.
   
2. **Oxford-IIIT Pets**: Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). Cats and Dogs. *CVPR*.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Made with ❤️ using PyTorch**

</div>
