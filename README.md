# EndoWLI-ResNet

**Gastric lesion classification from endoscopy images — from model training to desktop and offline Android inference.**

Academic deep learning project by **Sevenç Önal · Computer Engineering · Iğdır University**.

This project compares three residual convolutional neural networks (ResNet18, ResNet34 and ResNet50) on a patient-disjoint, class-balanced subset of EndoWLI-NBI. It covers the complete workflow: data preparation, transfer learning, quantitative evaluation, Grad-CAM visual explanations and application deployment.

## Results at a glance

**ResNet34 achieved the highest image-level test accuracy (75.83%, 273/360) and macro F1 (76.49%) among the three models.**

| Model | Best epoch | Accuracy | Macro precision | Macro recall | Macro F1 | Macro ROC-AUC (OvR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | 20 | 72.50% | 73.95% | 72.50% | 73.04% | 90.41% |
| **ResNet34** | **84** | **75.83%** | **77.64%** | **75.83%** | **76.49%** | **92.30%** |
| ResNet50 | 32 | 73.89% | 74.16% | 73.89% | 73.99% | 91.65% |

These are image-level results from the same 360-image test set, not patient-level accuracy or clinical validation. The original aggregate reports and exact training configurations are included in [results/](results/README.md); local paths have been made relative.

### Confusion matrices

| ResNet18 | ResNet34 | ResNet50 |
| :---: | :---: | :---: |
| ![ResNet18 test confusion matrix](results/ResNet18/confusion_matrix.png) | ![ResNet34 test confusion matrix](results/ResNet34/confusion_matrix.png) | ![ResNet50 test confusion matrix](results/ResNet50/confusion_matrix.png) |

Each true class has 90 test images. ResNet34 correctly classified 58 EGC, 62 HGIN, 75 IM&CG and 78 LGIN images. EGC and HGIN are the most frequent source of mutual confusion (58 cross-class errors).

### ResNet34 learning curves

| Training and validation accuracy | Training and validation loss |
| :---: | :---: |
| ![ResNet34 accuracy](results/ResNet34/accuracy.png) | ![ResNet34 loss](results/ResNet34/loss.png) |

[ResNet18 learning curves and metrics](results/ResNet18/) · [ResNet34 learning curves and metrics](results/ResNet34/) · [ResNet50 learning curves and metrics](results/ResNet50/)

## Dataset and experimental design

The original EndoWLI-NBI collection contains 11,971 labelled images from 868 patients. See the [dataset paper](https://doi.org/10.1038/s41597-026-07567-8) and [dataset record](https://doi.org/10.6084/m9.figshare.32056260).

| Class | Meaning |
| --- | --- |
| EGC | Early gastric cancer |
| HGIN | High-grade intraepithelial neoplasia |
| IM&CG | Intestinal metaplasia and chronic gastritis |
| LGIN | Low-grade intraepithelial neoplasia |

The final experiment selected 600 images per class, with patient-level separation.

| Split | Images | Images per class | Patients |
| --- | ---: | ---: | ---: |
| Training | 1,680 | 420 | 566 |
| Validation | 360 | 90 | 175 |
| Test | 360 | 90 | 127 |
| Total | 2,400 | 600 | 868 |

Audit of the archived final split manifest found **zero shared patient IDs and zero shared exact pixel hashes** between every pair of splits. This mitigates patient leakage and exact duplicates; it does not prove the absence of near-duplicates or external-domain biases. The patient manifest itself is not included.

### Training pipeline

1. Patient-group split and exact pixel duplicate checks.
2. RGB conversion, aspect-ratio-preserving letterbox resize to 224 × 224 and normalization; augmentation during training.
3. ImageNet-pretrained ResNet fine-tuning using PyTorch and timm.
4. AdamW (learning rate 0.0001, weight decay 0.001), batch size 16, seed 42, frozen batch normalization, last two stages fine-tuned, dropout 0.3 and gradient clipping at 1.0.
5. Up to 200 epochs; early stopping after 45 epochs without improvement in validation macro F1. The best validation checkpoint is evaluated on the test set.
6. Grad-CAM highlights influential image regions for the predicted class.

The retained runs stopped at epochs 65, 129 and 77 (ResNet18, ResNet34 and ResNet50). Training was performed in Colab using CUDA, with FP32 precision; see the recorded per-model settings for the original software versions.

## Applications

### Desktop — Python / PySide6

Select a trained checkpoint and an endoscopy image to display the predicted class, class scores and Grad-CAM heatmap. Export a visual report locally. CPU and CUDA are supported.

[Desktop and training guide](ResNet_Project/EndoWLI_v2/README.md)

### Android — Kotlin / ONNX Runtime

Native Android app with on-device inference, model switching, gallery import, prediction scores and Grad-CAM. The app does not request internet permission. It is designed for Android 8.0 or newer. The original development notes report parity checks against Python on 360 ONNX test inputs and 20 Android emulator inputs per model.

[Android setup, export and validation guide](Android_EndoWLI/README.md)

## Quick start

This repository deliberately excludes clinical images, patient records, trained checkpoints, ONNX weights, test-image fixtures and the APK. To reproduce the original results, restore the privately archived data and checkpoints with their original paths. The public source alone cannot perform trained inference.

From the repository root in Windows PowerShell (Python 3.12):

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r .\ResNet_Project\EndoWLI_v2\requirements.txt
& $python -m pip install -r .\ResNet_Project\EndoWLI_v2\requirements-app.txt
& $python .\ResNet_Project\EndoWLI_v2\app.py --device auto
```

The CUDA wheel versions above reproduce the original Windows development setup, not the Colab training environment. CPU-only users should choose compatible PyTorch CPU wheels. Select a trusted `best.pt` in the desktop interface or pass `--checkpoint`. See the component guides for training, testing and Android export.

## Repository layout

```text
EndoWLI-ResNet/
├── ResNet_Project/EndoWLI_v2/  Python training, evaluation and desktop GUI
├── Android_EndoWLI/            Native Android application and export tools
├── results/                   Aggregate metrics, confusion matrices and learning curves
├── requirements-full.txt      Original Windows environment snapshot
└── README.md
```

## Limitations and responsible use

The balanced sample is not representative of clinical prevalence. The test set is from the same source collection, not an external hospital cohort; it contains multiple images per patient. Training and validation curves show overfitting, and the scores are not calibrated clinical probabilities. Grad-CAM is an explanation aid, not a validated lesion segmentation or diagnosis.

**For academic research and education only. Not intended for clinical diagnosis or treatment decisions.**

## Acknowledgements and usage rights

- EndoWLI-NBI: Wang et al. (2026), *Scientific Data*, [DOI](https://doi.org/10.1038/s41597-026-07567-8).
- ResNet architecture: He et al., *Deep Residual Learning for Image Recognition* ([paper](https://arxiv.org/abs/1512.03385)).
- Developed as a university deep learning project, adapting a course-provided classification workflow.

The dataset and third-party components have their own terms. No general redistribution license is asserted for the adapted project source while upstream course-material rights remain unconfirmed. See [publication checklist](docs/PUBLICATION.md).
