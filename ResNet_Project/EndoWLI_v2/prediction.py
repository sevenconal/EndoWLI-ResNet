import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from image_files import open_rgb, write_csv
from pipeline import (
    add_example_args, device_for, example_paths, load_model, make_transform, prediction_row, timestamp,
)


def save_example(image, row, classes, path):
    fig, (scan, scores) = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    scan.imshow(image)
    scan.set_title(f'Orijinal | Gerçek: {row["true_label"] or "Bilinmiyor"}')
    scan.set_axis_off()
    probabilities = [row[f'prob_{label}'] for label in classes]
    colors = ['#227b78' if label == row['predicted_label'] else '#cbd5e1' for label in classes]
    bars = scores.barh(classes, probabilities, color=colors)
    scores.invert_yaxis()
    scores.bar_label(bars, labels=[f'{prob:.1%}' for prob in probabilities], padding=3)
    scores.set(xlim=(0, 1.18), xticks=[0, 0.25, 0.5, 0.75, 1], xlabel='Softmax skoru',
               title=f'Tahmin: {row["predicted_label"]}')
    fig.savefig(path, dpi=170)
    plt.close(fig)


def prediction(args):
    device = device_for(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    classes = checkpoint['classes']
    items = example_paths(args, classes)
    transform = make_transform(checkpoint['preprocess'])
    partition = 'single_image' if args.image else args.split
    out = args.output / 'prediction' / f'{args.checkpoint.parent.name}_{partition}_{timestamp()}'
    out.mkdir(parents=True)
    rows = []
    with torch.inference_mode():
        for idx, (path, truth, name) in enumerate(items, start=1):
            image = open_rgb(path)
            tensor = transform(image).unsqueeze(0).to(device)
            probabilities = model(tensor)[0].float().softmax(dim=0).cpu().numpy()
            row = prediction_row(name, truth, probabilities, classes)
            figure = f'{idx:04d}.png'
            save_example(image, row, classes, out / figure)
            rows.append(row | {'figure': figure})
    write_csv(out / 'predictions.csv', list(rows[0]), rows)
    print(f'{len(rows)} tahmin görseli: {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Orijinal görüntü, gerçek etiket ve tahmin skorlarını görselleştir.')
    add_example_args(parser)
    try:
        prediction(parser.parse_args())
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f'Hata: {error}\n')
