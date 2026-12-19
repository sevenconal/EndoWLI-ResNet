import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate

from image_files import open_rgb, write_csv
from pipeline import (
    add_example_args, device_for, example_paths, letterbox_geometry, load_model, make_transform, timestamp,
)


def spatial_features(features, model):
    if not isinstance(features, torch.Tensor) or features.ndim != 4:
        raise ValueError('Grad-CAM için modelin 4B uzamsal CNN özellik haritası üretmesi gerekir.')
    if getattr(model, 'output_fmt', None) == 'NHWC':
        return features.permute(0, 3, 1, 2)
    return features


def explain(model, tensor, original_size, preprocess, requested):
    features = model.forward_features(tensor)
    spatial = spatial_features(features, model)
    logits = model.forward_head(features)
    probabilities = logits[0].detach().float().softmax(dim=0)
    predicted = probabilities.argmax().item()
    target = predicted if requested is None else requested
    gradients = torch.autograd.grad(logits[0, target], features)[0]
    gradients = spatial_features(gradients, model)
    weights = gradients.float().mean(dim=(2, 3), keepdim=True)
    cam = (spatial.detach().float() * weights).sum(dim=1, keepdim=True).relu()
    size = preprocess['image_size']
    left, top, width, height = letterbox_geometry(*original_size, size)
    cam = interpolate(cam, size=(size, size), mode='bilinear', align_corners=False)[0, 0]
    cam = cam[top:top + height, left:left + width]
    cam = cam - cam.min()
    maximum = cam.max().item()
    if maximum > 0:
        cam = cam / maximum
    pixels = Image.fromarray(cam.cpu().numpy()).resize(original_size, Image.Resampling.BILINEAR)
    return np.asarray(pixels), predicted, probabilities[predicted].item(), target


def plot_cam(image, heat, truth, prediction, score, target, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout='constrained')
    axes[0].imshow(image)
    axes[0].set_title(f'Orijinal | Gerçek: {truth or "Bilinmiyor"}')
    axes[1].imshow(heat, cmap='inferno', vmin=0, vmax=1)
    axes[1].set_title(f'Grad-CAM | Hedef: {target}')
    axes[2].imshow(image)
    axes[2].imshow(heat, cmap='inferno', vmin=0, vmax=1, alpha=0.65 * heat)
    axes[2].set_title(f'Bindirme | Tahmin: {prediction} ({score:.1%})')
    for ax in axes:
        ax.set_axis_off()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def grad_cam(args):
    device = device_for(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    if not hasattr(model, 'forward_features') or not hasattr(model, 'forward_head'):
        raise ValueError('Model Grad-CAM için forward_features ve forward_head sağlamalı.')
    classes = checkpoint['classes']
    if args.target_class is not None and args.target_class not in classes:
        raise ValueError(f'--target-class bu sınıflardan biri olmalı: {", ".join(classes)}')
    preprocess = checkpoint['preprocess']
    transform = make_transform(preprocess)
    items = example_paths(args, classes)
    partition = 'single_image' if args.image else args.split
    out = args.output / 'grad_cam' / f'{args.checkpoint.parent.name}_{partition}_{timestamp()}'
    out.mkdir(parents=True)
    rows = []
    for i, (path, truth, name) in enumerate(items, start=1):
        image = open_rgb(path)
        requested = args.target_class if args.target_class is not None else truth if args.target_true else None
        target_idx = classes.index(requested) if requested is not None else None
        tensor = transform(image).unsqueeze(0).to(device).requires_grad_()
        heat, predicted, score, target = explain(model, tensor, image.size, preprocess, target_idx)
        figure = f'{i:04d}.png'
        plot_cam(image, heat, truth, classes[predicted], score, classes[target], out / figure)
        rows.append({'image': name, 'true_label': truth, 'predicted_label': classes[predicted],
                     'confidence': score, 'target_class': classes[target], 'figure': figure})
    write_csv(out / 'grad_cam.csv', list(rows[0]), rows)
    print(f'{len(rows)} Grad-CAM görseli: {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Son CNN özellik haritasından Grad-CAM üret.')
    add_example_args(parser)
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--target-class', help='Varsayılan hedef, modelin tahmin ettiği sınıftır.')
    target.add_argument('--target-true', action='store_true', help='Gerçek sınıfı hedefle.')
    args = parser.parse_args()
    if args.image is not None and args.target_true:
        parser.error('--target-true, sınıf etiketi olan bir veri bölümü gerektirir.')
    try:
        grad_cam(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f'Hata: {error}\n')
