# Recorded experiment results

These files are sourced from the archived final ResNet training and test reports, not from a new training run. The three selected runs were evaluated against the identical balanced image test set (360 images, 90 per class).

| Model | Best epoch | Completed epochs | Correct / total | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | 20 | 65 | 261 / 360 | 72.50% | 73.04% |
| ResNet34 | 84 | 129 | 273 / 360 | 75.83% | 76.49% |
| ResNet50 | 32 | 77 | 266 / 360 | 73.89% | 73.99% |

For each model: `settings.json` records training configuration; `history.csv`, `accuracy.png` and `loss.png` record the learning curves; `metrics.json`, `per_class_metrics.csv`, `confusion_matrix.csv` and `confusion_matrix.png` contain aggregate test results.

The archived confusion matrices were checked for 90 images per row and for agreement between diagonal totals and reported accuracy. Local machine and Colab storage paths in the JSON were normalized. No predictions CSV, individual medical images, patient identifiers or trained weights are included.

| Model | Configuration | Metrics | Class report | Confusion matrix |
| --- | --- | --- | --- | --- |
| ResNet18 | [JSON](ResNet18/settings.json) | [JSON](ResNet18/metrics.json) | [CSV](ResNet18/per_class_metrics.csv) | [PNG](ResNet18/confusion_matrix.png) |
| ResNet34 | [JSON](ResNet34/settings.json) | [JSON](ResNet34/metrics.json) | [CSV](ResNet34/per_class_metrics.csv) | [PNG](ResNet34/confusion_matrix.png) |
| ResNet50 | [JSON](ResNet50/settings.json) | [JSON](ResNet50/metrics.json) | [CSV](ResNet50/per_class_metrics.csv) | [PNG](ResNet50/confusion_matrix.png) |
