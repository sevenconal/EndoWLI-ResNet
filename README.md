# EndoWLI-ResNet

Deep learning for gastric lesion classification using endoscopic images.

## Overview

This academic project compares ResNet18, ResNet34 and ResNet50
using the EndoWLI-NBI dataset.

The project includes model training, patient-level data splitting,
performance evaluation, Grad-CAM explainability, a Python desktop
application and a native Android application using ONNX Runtime.

## Dataset

- 4 classes: IM&CG, LGIN, HGIN and EGC
- 2,400 images in the final ResNet experiment
- Training: 1,680 images
- Validation: 360 images
- Test: 360 images
- Patient-level separation to prevent data leakage

## Test Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 72.50% | 73.95% | 72.50% | 73.04% | 90.41% |
| **ResNet34** | **75.83%** | **77.64%** | **75.83%** | **76.49%** | **92.30%** |
| ResNet50 | 73.89% | 74.16% | 73.89% | 73.99% | 91.65% |

ResNet34 achieved the highest image-level test accuracy and Macro F1.

## ResNet34 Training Performance

![Accuracy](results/ResNet34/accuracy.png)

![Loss](results/ResNet34/loss.png)

## Technologies

- Python, PyTorch, TorchVision, timm
- Transfer Learning
- Grad-CAM
- Kotlin, Android SDK
- ONNX Runtime
- CUDA and Google Colab

## Project Structure

- ResNet_Project: Training, evaluation and desktop application
- Android_EndoWLI: Native Android application
- results: Training histories and performance graphs

## Model Weights and Data

Datasets and trained model weights are archived separately.
The Android source requires exported ONNX models to run.
See the component README files for setup instructions.

## Disclaimer

This project is intended for academic research and educational
purposes, not clinical diagnosis.

## Author

Sevenc Onal - Computer Engineering, Igdir University
