# Multimodal Property Valuation (Satellite Imagery + Tabular Data)

## Overview

End-to-end **multimodal regression system** for property price prediction that fuses **structured housing attributes** with **satellite imagery**.
The model captures both **economic fundamentals** and **visual neighborhood context**, improving valuation accuracy over tabular-only baselines.

---

## Problem

Traditional real-estate pricing models rely on tabular data (area, rooms, income, location) and ignore visual signals such as:

* Urban density
* Infrastructure layout
* Environmental context

This project evaluates whether **CNN-extracted visual embeddings** from satellite images improve price prediction when combined with structured features.

---

## Data

**Inputs**

* Tabular features: numerical + categorical housing attributes
* Images: satellite image per property (lat–long mapped)

**Target**

* Property price (log-transformed)

**Quality Controls**

* Strict ID alignment across modalities
* Explicit filtering of missing images
* Leakage-safe preprocessing using train-only fitting

---

## Exploratory Data Analysis

* Strong **right skew** in price distribution → log transformation applied
* Clear **geospatial clustering** of prices
* Tabular features alone insufficient to capture neighborhood quality

---

## Feature Engineering

**Tabular**

* Numerical: `StandardScaler`
* Categorical: `OneHotEncoder`
* Combined via `ColumnTransformer` for reproducibility

**Images**

* ImageNet normalization
* Resizing + tensor conversion
* Lazy loading for memory efficiency

---

## Model Architecture

**Image Encoder**

* ResNet18 (ImageNet pretrained)
* Classification head removed → dense embeddings

**Fusion**

* Concatenation of image embeddings + tabular features
* Fully connected regression head

**Rationale**

* Early fusion enables joint representation learning while keeping architecture interpretable and debuggable

---

## Training

* Loss: MSE (on log-price)
* Optimizer: Adam
* Batch size: 32
* Device-aware training (CPU/GPU)
* Modular PyTorch pipeline (dataset, model, training loop)

---

## Evaluation & Inference

* Inference under `torch.no_grad()`
* Predictions transformed back to original price scale
* Outputs exported as CSV for downstream use

**Outcome**

* Multimodal model shows consistent improvement over tabular-only baseline
* Visual features particularly impactful in dense urban regions

---

## Results and Evaluation

### Model Performance

| Model                   | Val RMSE | Val R²  | Notes                                                               |
| ----------------------- | -------- | ------  | ------------------------------------------------------------------- |
| **Tabular (GBR)**       | 0.1703   | 0.8964  | Strong performance using structural and economic features only      |
| **Image-Only (ResNet)** | ~0.348   | ~0.567  | Captures visual/environmental context but lacks economic signals    |
| **Fusion (Optimized)**  | ~0.240   | ~0.822  | Substantial improvement over image-only; tabular model remains best |

### Key Findings

* **Modality Contribution:**
  Tabular features provide the strongest predictive signal, achieving the highest standalone performance (R² = 0.8964).

* **Fusion vs. Image-Only:**
  The fusion model improves R² by approximately **+0.25** over the image-only baseline (0.822 vs. 0.567), demonstrating that structured features are essential for accurate predictions and that multimodal learning significantly enhances visual-only models.

* **Fusion vs. Tabular:**
  Despite incorporating visual features, the fusion model underperforms the tabular-only model by approximately **−0.07 R²**, suggesting that visual information adds limited incremental value beyond strong structured inputs in the current architecture.

* **Overfitting Control:**
  Data augmentation, dropout, and learning-rate scheduling were applied to stabilize training and reduce overfitting risk in image and fusion models.

---

## Engineering Highlights

* Custom multimodal `Dataset` with lazy image loading
* Leakage-safe preprocessing pipeline
* Clean separation of preprocessing, modeling, and inference
* Designed for scalability and experimentation

---

## Limitations

* Static satellite imagery (no temporal modeling)
* Potential spatial bias
* Image capture date may not align with sale date

---

## Future Improvements

* Attention-based or transformer fusion
* Temporal satellite imagery
* Explainability (Grad-CAM)
* Region-aware geospatial embeddings

---

## Tech Stack

* Python, PyTorch, torchvision
* scikit-learn
* pandas, numpy

* matplotlib

