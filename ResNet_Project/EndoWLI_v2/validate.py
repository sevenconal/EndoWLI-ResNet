import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score,
)

from image_files import write_csv
from pipeline import (
    ScanDataset, add_inference_args, device_for, load_model, make_loader, make_transform,
    nonnegative_int, positive_int, prediction_row, timestamp,
)


def add_validation_args(parser):
    add_inference_args(parser)
    parser.add_argument('--batch-size', type=positive_int, default=16)
    parser.add_argument('--num-workers', type=nonnegative_int, default=0, help='Veri yükleme süreçleri (varsayılan 0).')


def compute_metrics(actual, probabilities, classes):
    indices = np.arange(len(classes))
    predicted = probabilities.argmax(axis=1)
    matrix = confusion_matrix(actual, predicted, labels=indices)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=indices, average=None, zero_division=0,
    )
    metrics = []
    for i, name in enumerate(classes):
        is_class = actual == i
        tp = matrix[i, i]
        fp = matrix[:, i].sum() - tp
        negatives = len(actual) - support[i]
        metrics.append({
            'class': name, 'support': int(support[i]), 'precision': float(precision[i]),
            'recall_sensitivity': float(recall[i]), 'specificity': float(1 - fp / negatives),
            'f1': float(f1[i]), 'roc_auc_ovr': float(roc_auc_score(is_class, probabilities[:, i])),
            'average_precision_ovr': float(average_precision_score(is_class, probabilities[:, i])),
        })
    return matrix, metrics, {
        'n_images': len(actual), 'accuracy': float(np.mean(predicted == actual)),
        'balanced_accuracy': float(recall.mean()), 'macro_recall': float(recall.mean()), 'macro_precision': float(precision.mean()),
        'macro_f1': float(f1.mean()), 'weighted_f1': float(np.average(f1, weights=support)),
        'macro_specificity': float(np.mean([row['specificity'] for row in metrics])),
        'macro_roc_auc_ovr': float(np.mean([row['roc_auc_ovr'] for row in metrics])),
        'macro_average_precision_ovr': float(np.mean([row['average_precision_ovr'] for row in metrics])),
    }


def save_confusion(out, matrix, classes):
    fields = [f'pred_{name}' for name in classes]
    write_csv(out / 'confusion_matrix.csv', ['true_class', *fields], (
        {'true_class': name, **dict(zip(fields, row))} for name, row in zip(classes, matrix)
    ))
    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    plotted = ax.imshow(matrix, cmap='Blues')
    fig.colorbar(plotted, ax=ax, shrink=0.8, label='Görüntü sayısı')
    ax.set(xticks=range(len(classes)), xticklabels=classes, yticks=range(len(classes)), yticklabels=classes,
           xlabel='Tahmin', ylabel='Gerçek sınıf', title='Karışıklık matrisi')
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, int(count), ha='center', va='center', color='white' if count > matrix.max() / 2 else 'black')
    fig.savefig(out / 'confusion_matrix.png', dpi=200)
    plt.close(fig)


def write_report(out, summary, metrics):
    lines = [f'# {summary["model"]} · {summary["split"]}', '',
             f'Checkpoint: `{summary["checkpoint"]}`', '',
             f'Seçilen epoch: {summary["best_epoch"]}', '',
             '| Metrik | Değer |', '|---|---:|']
    labels = {
        'n_images': 'Görüntü sayısı', 'loss': 'Cross-entropy', 'accuracy': 'Accuracy',
        'balanced_accuracy': 'Balanced accuracy', 'macro_precision': 'Macro precision',
        'macro_recall': 'Macro Recall', 'macro_f1': 'Macro F1', 'weighted_f1': 'Ağırlıklı F1', 'macro_specificity': 'Macro özgüllük',
        'macro_roc_auc_ovr': 'Macro ROC-AUC (OvR)',
        'macro_average_precision_ovr': 'Macro average precision (OvR)',
    }
    for field, label in labels.items():
        value = summary[field]
        lines.append(f'| {label} | {value if isinstance(value, int) else f"{value:.4f}"} |')
    lines.extend(['', '## Sınıf bazında', '',
                  '| Sınıf | N | Precision | Duyarlılık | Özgüllük | F1 | ROC-AUC | AP |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in metrics:
        values = [str(row['class']), str(row['support'])]
        values += [f'{row[k]:.4f}' for k in list(row)[2:]]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines.extend(['', '![Karışıklık matrisi](confusion_matrix.png)', ''])
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def validate(args, checkpoint_path):
    device = device_for(args.device)
    model, checkpoint = load_model(checkpoint_path, device)
    classes = checkpoint['classes']
    dataset = ScanDataset(args.data / args.split, classes, make_transform(checkpoint['preprocess']))
    loader = make_loader(dataset, args.batch_size, args.num_workers, device)
    actual, probabilities, names, sample_losses = [], [], [], []
    max_abs_logit = 0.0
    loss = 0.0
    with torch.inference_mode():
        for images, labels, paths in loader:
            logits = model(images.to(device, non_blocking=True)).float()
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f'Nonfinite logits: {paths}')
            batch_loss = torch.nn.functional.cross_entropy(logits, labels.to(device), reduction='none')
            if not torch.isfinite(batch_loss).all().item():
                raise RuntimeError(f'Nonfinite loss: {paths}')
            loss += batch_loss.sum().item()
            sample_losses.extend(batch_loss.cpu().tolist())
            max_abs_logit = max(max_abs_logit, logits.abs().max().item())
            probabilities.append(logits.softmax(dim=1).cpu().numpy())
            actual.append(labels.numpy())
            names.extend(paths)
    actual = np.concatenate(actual)
    probabilities = np.concatenate(probabilities)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise RuntimeError('Invalid probabilities')
    matrix, metrics, summary = compute_metrics(actual, probabilities, classes)
    summary.update(model=checkpoint['model'], split=args.split, best_epoch=checkpoint['best_epoch'],
                   checkpoint=str(checkpoint_path.resolve()), loss=loss / len(actual),
                   max_sample_loss=max(sample_losses), max_abs_logit=max_abs_logit)
    out = args.output / 'validation' / f'{checkpoint_path.parent.name}_{args.split}_{timestamp()}'
    out.mkdir(parents=True)
    rows = [dict(prediction_row(path, classes[label], probs, classes), cross_entropy=ce)
            for path, label, probs, ce in zip(names, actual, probabilities, sample_losses)]
    write_csv(out / 'predictions.csv', list(rows[0]), rows)
    write_csv(out / 'per_class_metrics.csv', list(metrics[0]), metrics)
    save_confusion(out, matrix, classes)
    write_report(out, summary, metrics)
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'{checkpoint["model"]} | {args.split} | accuracy={summary["accuracy"]:.4f} | '
          f'macro-F1={summary["macro_f1"]:.4f} | {out}', flush=True)
    return summary | {'report_dir': str(out)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Bir checkpoint için validation/test raporu oluştur.')
    add_validation_args(parser)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    try:
        validate(args, args.checkpoint)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f'Hata: {error}\n')
