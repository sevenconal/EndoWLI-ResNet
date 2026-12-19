# Training, evaluation and desktop inference

This component contains the ResNet experiment, patient-aware splitter, evaluation pipeline, Grad-CAM tools and PySide6 desktop application. Run the examples below from the repository root in Windows PowerShell after creating the environment described in the [main README](../../README.md).

## Data preparation

Restore the original privately archived `Dataset_resnet` for exact reproduction. Expected structure:

```text
Dataset_resnet/
  train/       EGC/  HGIN/  IM&CG/  LGIN/
  validation/ EGC/  HGIN/  IM&CG/  LGIN/
  test/        EGC/  HGIN/  IM&CG/  LGIN/
  split_manifest.csv
```

A new experiment may instead use the patient-aware splitting tool with an authorized local copy of the original dataset and a CSV mapping relative image paths to patient IDs:

```powershell
$python = ".\.venv\Scripts\python.exe"
$code = ".\ResNet_Project\EndoWLI_v2"
& $python "$code\split.py" --source ".\EndoWLI-NBI Dataset\EndoWLI-NBI" --patient-csv ".\EndoWLI-NBI Dataset\EndoWLI-NBI\patients.csv" --output ".\Dataset_resnet_new" --per-class 600 --seed 42
```

The splitter requires identifiers for each image; the CSV is not shipped here. Use `--prior-manifest` when preserving earlier patient assignments is required. It refuses to overwrite an existing destination and checks exact pixel duplicates. A new split is not guaranteed to match the historical patient assignment: use the original private manifest and prepared data for exact comparison. Do not shift previously evaluated patients into training to claim independent validation.

## Train

The final three runs used the following common configuration. The recorded settings in [results](../../results/) contain model-specific parameters and the historical software versions. Run the command on a restored final dataset:

```powershell
& $python "$code\train_all.py" --data .\Dataset_resnet --output .\output_resnet --models resnet18 resnet34 resnet50 --epochs 200 --patience 45 --batch-size 16 --accum-steps 1 --image-size 224 --optimizer adamw --lr 0.0001 --weight-decay 0.001 --transfer-learning --augmentation --no-amp --freeze-bn --no-class-weighted --grad-clip 1 --fine-tune-last-stages 2 --dropout 0.3 --num-workers 2 --best-by val_macro_f1 --device cuda --seed 42
```

On limited GPU memory, reduce batch size and increase accumulation steps to keep the effective batch size similar; this is a new configuration and results may differ. CPU is supported but slower. The original runs used Colab CUDA and timm 1.0.31.

Each run saves `best.pt`, `settings.json`, `history.csv` and the loss/accuracy figures. Checkpoints are selected by validation macro F1, not test performance.

## Test and explain

Use the exact best checkpoint from a completed training run (or restore the archived one). Example for the historical ResNet34:

```powershell
$checkpoint = ".\output_resnet\train\resnet34_20261212T222322_673608Z\best.pt"
& $python "$code\validate.py" --data .\Dataset_resnet --output .\output_resnet_test --checkpoint $checkpoint --split test --device auto --batch-size 16
& $python "$code\grad_cam.py" --data .\Dataset_resnet --output .\output_resnet_gradcam --checkpoint $checkpoint --split test --device auto --per-class 5
```

Reports include metrics, per-class results and confusion matrix. Keep per-image outputs and Grad-CAM overlays private unless redistribution and privacy permissions are confirmed.

## Desktop application

```powershell
& $python -m pip install -r "$code\requirements-app.txt"
& $python "$code\app.py" --checkpoint $checkpoint --device auto
```

Alternatively, omit `--checkpoint` and select a trusted `best.pt` through the UI. Load an endoscopic image, inspect class scores and the Grad-CAM view, and optionally export the local visualization.

This is a research prototype, not diagnostic software.
