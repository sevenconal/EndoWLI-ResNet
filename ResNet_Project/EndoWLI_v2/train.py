import argparse
import csv
import math
import json
from itertools import islice
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.metrics import f1_score

from pipeline import (
    MODEL_NAMES, EndoscopyAugmentation, ScanDataset, device_for, make_loader, make_model, make_transform,
    model_key, nonnegative_int, positive_int, preprocessing_config, read_classes,
    seed_everything, timestamp,
)

# Başlangıç LR değerleri (transfer açık, sıfırdan eğitim). --lr ile değiştirilebilir.
# SGD: momentum 0.9 ve Nesterov ile 0.001 veya 0.01.
# AdamW: 0.0003 veya 0.001. Ağırlık azalması --weight-decay ile ayarlanabilir.
# Adam: 0.0001 veya 0.001. MuSGD: 0.001 veya 0.01.
LEARNING_RATES = {
    'sgd': (1e-3, 1e-2), 'adamw': (3e-4, 1e-3), 'adam': (1e-4, 1e-3), 'musgd': (1e-3, 1e-2),
}
HISTORY_COLUMNS = ['epoch', 'lr', 'train_loss', 'train_accuracy', 'train_macro_f1',
                   'val_loss', 'val_accuracy', 'val_macro_f1', 'train_max_sample_loss', 'val_max_sample_loss',
                   'train_max_abs_logit', 'val_max_abs_logit']


def add_train_args(parser):
    parser.add_argument('--data', type=Path, default=Path('Dataset'))
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--epochs', type=positive_int, default=200)
    parser.add_argument('--patience', type=positive_int, default=45)
    parser.add_argument('--batch-size', type=positive_int, default=2)
    parser.add_argument('--accum-steps', type=positive_int, default=8,
                        help='Gradyan biriktirme adımı (varsayılan 1, her batch için bir güncelleme).')
    parser.add_argument('--image-size', type=positive_int, default=224, help='Kare giriş boyutu, ör. 224 veya 384.')
    parser.add_argument('--optimizer', type=str.lower, choices=LEARNING_RATES, default='adamw')
    parser.add_argument('--lr', type=float, help='Boşsa optimizer ve transfer ayarına göre seçilir.')
    parser.add_argument('--weight-decay', type=float, default=1e-3)
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD ve MuSGD için.')
    parser.add_argument('--transfer-learning', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--augmentation', action=argparse.BooleanOptionalAction, default=True,
                        help='Eğitimde TorchVision dönüşümleri (varsayılan açık).')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=False, help='CUDA karma hassasiyet.')
    parser.add_argument('--fine-tune-last-stages', type=nonnegative_int, default=0,
                        help='EfficientNet last stages + head; 0 trains full model.')
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--freeze-bn', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--class-weighted', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--pilot-epochs', type=nonnegative_int, default=0)
    parser.add_argument('--max-train-batches', type=nonnegative_int, default=0)
    parser.add_argument('--best-by', choices=['val_macro_f1', 'val_accuracy', 'val_loss'], default='val_macro_f1')
    parser.add_argument('--seed', type=nonnegative_int, default=42)
    parser.add_argument('--num-workers', type=nonnegative_int, default=0, help='Veri yükleme süreçleri (varsayılan 0).')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0 veya mps')


def make_optimizer(model, args, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    options = dict(lr=lr, weight_decay=args.weight_decay)
    if args.optimizer == 'adamw':
        return torch.optim.AdamW(params, **options)
    if args.optimizer == 'adam':
        return torch.optim.Adam(params, **options)
    momentum = dict(momentum=args.momentum, nesterov=args.momentum > 0)
    if args.optimizer == 'sgd':
        return torch.optim.SGD(params, **options, **momentum)
    try:
        from ultralytics.optim.muon import MuSGD
    except ImportError as error:
        raise RuntimeError('MuSGD için pip install -r requirements-musgd.txt çalıştırın.') from error
    return MuSGD([
        {'params': [p for p in params if p.ndim in (2, 4)], 'use_muon': True},
        {'params': [p for p in params if p.ndim not in (2, 4)], 'use_muon': False},
    ], **options, **momentum)


def run_epoch(model, loader, device, n_classes, amp, *, optimizer=None, scaler=None,
              accum_steps=1, freeze_bn=True, class_weights=None, grad_clip=1.0, max_batches=0):
    training = optimizer is not None
    model.train(training)
    if training:
        # Frozen blocks stay in inference mode; trainable blocks keep dropout behavior.
        for module in getattr(model, '_frozen_blocks', ()):
            module.eval()
    if training and freeze_bn:
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()  # fixed pretrained running statistics; affine weights remain trainable
    true_batches, predicted_batches = [], []
    loss_sum = 0.0
    max_sample_loss = 0.0
    max_abs_logit = 0.0
    window_samples = 0
    steps = min(len(loader), max_batches) if max_batches else len(loader)
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for step, (images, labels, paths) in enumerate(islice(loader, steps), start=1):
            size = labels.numel()
            true_batches.append(labels)
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = model(images).float()
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f'Nonfinite logits at batch {step}: {paths}')
            losses = torch.nn.functional.cross_entropy(logits, labels, reduction='none')
            loss = (losses * class_weights[labels]).sum() if training and class_weights is not None else losses.sum()
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Nonfinite loss at batch {step}: {paths}')
            if training:
                scaler.scale(loss).backward()
                window_samples += size
                if step % accum_steps == 0 or step == steps:
                    scaler.unscale_(optimizer)
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.div_(window_samples)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    window_samples = 0
            loss_sum += losses.detach().sum().item()
            max_sample_loss = max(max_sample_loss, losses.detach().max().item())
            max_abs_logit = max(max_abs_logit, logits.detach().abs().max().item())
            predicted_batches.append(logits.detach().argmax(dim=1).cpu())
    actual = torch.cat(true_batches).numpy()
    predicted = torch.cat(predicted_batches).numpy()
    return {'loss': loss_sum / len(actual), 'max_sample_loss': max_sample_loss,
            'max_abs_logit': max_abs_logit, 'accuracy': float(np.mean(actual == predicted)),
            'macro_f1': float(f1_score(actual, predicted, labels=range(n_classes), average='macro', zero_division=0))}


def save_history_plots(run_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (run_dir / 'history.csv').open(encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    for metric in ('accuracy', 'loss'):
        fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
        for part in ('train', 'val'):
            ax.plot([int(r['epoch']) for r in rows], [float(r[f'{part}_{metric}']) for r in rows], label=part)
        ax.set(xlabel='Epoch', ylabel=metric, title=f'Train / Validation {metric}')
        ax.legend()
        fig.savefig(run_dir / f'{metric}.png', dpi=160)
        plt.close(fig)


def train(args, name):
    lr = args.lr if args.lr is not None else LEARNING_RATES[args.optimizer][int(not args.transfer_learning)]
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError('LR pozitif, weight decay sıfır veya pozitif olmalı.')
    if not 0 <= args.momentum < 1:
        raise ValueError('Momentum [0, 1) aralığında olmalı.')
    seed_everything(args.seed)
    device = device_for(args.device)
    amp = args.amp and device.type == 'cuda'
    classes = read_classes(args.data / 'train')
    if len(classes) < 2:
        raise ValueError('Eğitim için en az iki sınıf gerekli.')
    model = make_model(name, len(classes), args.transfer_learning).to(device)
    if not 0 <= args.dropout < 1:
        raise ValueError('dropout must be in [0,1)')
    if hasattr(model, 'drop_rate'):
        model.drop_rate = args.dropout
    if args.fine_tune_last_stages:
        if not args.transfer_learning:
            raise ValueError('Pretrained model required.')

        stages = [model.layer1, model.layer2,
                  model.layer3, model.layer4]

        n = args.fine_tune_last_stages
        if not 1 <= n <= len(stages):
            raise ValueError('Invalid stage count.')

        model.requires_grad_(False)

        for stage in stages[-n:]:
            stage.requires_grad_(True)

        model.get_classifier().requires_grad_(True)

        model._frozen_blocks = (
            model.conv1, model.bn1,
            *stages[:-n]
        )
    preprocess = preprocessing_config(model, args.image_size)
    augmentation = EndoscopyAugmentation(args.seed) if args.augmentation else None
    training = ScanDataset(args.data / 'train', classes, make_transform(preprocess, augmentation))
    validation = ScanDataset(args.data / 'validation', classes, make_transform(preprocess))
    training_loader = make_loader(training, args.batch_size, args.num_workers, device, shuffle=True, seed=args.seed)
    validation_loader = make_loader(validation, args.batch_size, args.num_workers, device)
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError('grad-clip must be positive')
    if args.max_train_batches and not args.pilot_epochs:
        raise ValueError('max-train-batches is only allowed in pilot runs')
    if args.pilot_epochs > args.epochs:
        raise ValueError('pilot-epochs exceeds epochs')
    counts = np.bincount([label for _, label in training.samples], minlength=len(classes))
    weights = len(training) / (len(classes) * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device) if args.class_weighted else None
    optimizer = make_optimizer(model, args, lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    run_dir = args.output / 'train' / f'{model_key(name)}_{timestamp()}'
    run_dir.mkdir(parents=True)
    settings = vars(args).copy()
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in settings.items()}
    settings.update(lr=lr, device=str(device), amp=amp, torch_version=str(torch.__version__), timm_version=timm.__version__)
    if augmentation is not None:
        settings.update(augmentation_backend='TorchVision', augmentation_version=augmentation.version)
    settings.update(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), total_parameters=sum(p.numel() for p in model.parameters()), class_counts=dict(zip(classes, counts.tolist())), class_weights=dict(zip(classes, weights.tolist())) if args.class_weighted else None, reported_loss='unweighted_cross_entropy')
    (run_dir / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    augmentation_label = f'TorchVision {augmentation.version}' if augmentation is not None else 'kapalı'
    print(f'{name} | {device} | train={len(training)} val={len(validation)} | LR={lr:g} | '
          f'augmentation={augmentation_label} | {run_dir}', flush=True)
    best_key = None
    best_primary = -math.inf
    stale = 0
    with (run_dir / 'history.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for epoch in range(1, (args.pilot_epochs or args.epochs) + 1):
            train_stats = run_epoch(model, training_loader, device, len(classes), amp, optimizer=optimizer,
                                    scaler=scaler, accum_steps=args.accum_steps, freeze_bn=args.freeze_bn,
                                    class_weights=class_weights, grad_clip=args.grad_clip, max_batches=args.max_train_batches)
            val_stats = run_epoch(model, validation_loader, device, len(classes), False)
            row = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr']}
            row.update({f'train_{key}': value for key, value in train_stats.items()})
            row.update({f'val_{key}': value for key, value in val_stats.items()})
            if not all(math.isfinite(val) for val in row.values()):
                raise RuntimeError(f'Epoch {epoch}: sonlu olmayan kayıp veya metrik.')
            writer.writerow(row)
            file.flush()
            primary = -row['val_loss'] if args.best_by == 'val_loss' else row[args.best_by]
            if primary > best_primary:
                best_primary = primary
                stale = 0
            else:
                stale += 1
            key = (primary, -row['val_loss'])
            if best_key is None or key > best_key:
                if any(not torch.isfinite(v).all().item() for v in model.state_dict().values() if v.is_floating_point()):
                    raise RuntimeError('Nonfinite model state')
                best_key = key
                temporary = run_dir / '.best.pt.tmp'
                try:
                    torch.save({
                        'model': name, 'classes': classes, 'preprocess': preprocess,
                        'settings': settings, 'best_epoch': epoch, 'best_metrics': val_stats,
                        'state_dict': model.state_dict(),
                    }, temporary)
                    temporary.replace(run_dir / 'best.pt')
                finally:
                    temporary.unlink(missing_ok=True)
            scheduler.step()
            print(f'{epoch:03d}/{args.epochs:03d} | loss {row["train_loss"]:.4f}/{row["val_loss"]:.4f} | '
                  f'accuracy {row["train_accuracy"]:.4f}/{row["val_accuracy"]:.4f} | '
                  f'val macro-F1 {row["val_macro_f1"]:.4f} | val max CE {row["val_max_sample_loss"]:.2f} | val max logit {row["val_max_abs_logit"]:.2f}', flush=True)
            if stale >= args.patience:
                print(f'Early stopping: epoch {epoch}, patience={args.patience}', flush=True)
                break
    save_history_plots(run_dir)
    print(f'Best checkpoint: {run_dir / "best.pt"}', flush=True)
    return run_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Tek bir timm sınıflandırıcı eğit.')
    add_train_args(parser)
    parser.add_argument('--model', default='resnet18')
    parser.add_argument('--list-models', action='store_true')
    args = parser.parse_args()
    if args.list_models:
        print('\n'.join(MODEL_NAMES))
    else:
        try:
            train(args, args.model)
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f'Hata: {error}\n')
