# Image Forgery & Deepfake Detection Models

PyTorch-based binary image classification pipelines for detecting three types of image manipulation: **Copy-Move**, **Splicing**, and **Deepfake** (`0 = real`, `1 = forged`).

## Project Structure

```text
.
├── data/
│   ├── copy_move/
│   │   ├── train/{real,forged}/
│   │   └── val/{real,forged}/
│   ├── deepfake/
│   │   ├── train/{real,forged}/
│   │   └── val/{real,forged}/
│   └── splicing/
│       ├── train/{real,forged}/
│       └── val/{real,forged}/
├── datasets/
│   ├── copy_move_dataset.py
│   ├── deepfake_dataset.py
│   └── splicing_dataset.py
├── models/
│   ├── copy_move_model.py
│   ├── deepfake_model.py
│   └── splicing_model.py
├── results/
│   └── reports/
│       ├── copy_move_report.txt
│       ├── deepfake_report.txt
│       └── splicing_report.txt
├── train/
│   ├── train_copy_move.py
│   ├── train_deepfake.py
│   └── train_splicing.py
├── utils/
│   └── metrics.py
└── requirements.txt
```

## Dataset Summary

Total images: **3,535**

| Task | Train Real | Train Forged | Val Real | Val Forged | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copy-Move | 93 | 93 | 17 | 17 | 220 |
| Splicing | 593 | 384 | 207 | 90 | 1,274 |
| Deepfake | 856 | 789 | 225 | 171 | 2,041 |

## Model Architecture & Training Setup

Each task uses a lightweight 2-layer CNN (`CopyMoveModel`, `SplicingModel`, `DeepfakeModel`):

- **Input**: RGB images resized to `128 × 128` (`ToTensor()`)
- **Feature Extractor**: `Conv2d(3 → 16, k=3, pad=1)` + `ReLU` + `MaxPool2d(2, 2)` → `Conv2d(16 → 32, k=3, pad=1)` + `ReLU` + `MaxPool2d(2, 2)`
- **Classifier**: `Linear(32 × 32 × 32 → 128)` + `ReLU` + `Linear(128 → 2)`
- **Optimizer & Batch Size**: `Adam(lr=0.001)`, batch size `16`, automatic CUDA/CPU selection
- **Loss & Epochs**:
  - Copy-Move: `CrossEntropyLoss`, `10` epochs
  - Deepfake: `CrossEntropyLoss`, `10` epochs
  - Splicing: class-weighted `CrossEntropyLoss` (`[1.0, 593.0 / 384.0]`), `20` epochs

## Setup

```bash
pip install -r requirements.txt
```

Dependencies in `requirements.txt`: `torch`, `torchvision`, `scikit-learn`, `pillow`, `matplotlib`.

## Training & Evaluation

Run each training script from the repository root:

```bash
python train/train_copy_move.py
python train/train_splicing.py
python train/train_deepfake.py
```

Each script evaluates on the validation split using `utils/metrics.py` (`accuracy`, `precision`, `recall`, `f1_score`) and writes its report to `results/reports/`.

## Recorded Evaluation Results

From `results/reports/`:

| Model | Accuracy | Precision | Recall | F1 Score |
| --- | ---: | ---: | ---: | ---: |
| Copy-Move | 0.9824 | 0.8095 | 1.0000 | 0.8947 |
| Deepfake | 0.9303 | 0.8497 | 0.8818 | 0.9188 |
| Splicing | 0.9040 | 0.8915 | 0.91000 | 0.9338 |
