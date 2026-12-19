import argparse
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from image_files import class_dirs, iter_scans, open_rgb

MODEL_NAMES = (
    'resnet18', 'resnet50', 'resnet101',
    'densenet121', 'densenet161', 'densenet169', 'densenet201',
    'convnext_tiny', 'convnext_small', 'convnext_base',
    'inception_v3', 'inception_v4', 'inception_next_tiny',
    'efficientnet_b0', 'efficientnet_b2', 'efficientnet_b3', 'efficientnet_b5', 'tf_efficientnetv2_s',
)


def positive_int(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError('Değer en az 1 olmalı.')
    return n


def nonnegative_int(text):
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError('Değer negatif olamaz.')
    return n


def device_for(name):
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA bulunamadı. PyTorch CUDA kurulumunu kontrol edin veya --device cpu seçin.')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS bulunamadı. --device cpu seçebilirsiniz.')
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_classes(root):
    if not root.is_dir():
        raise ValueError(f'Veri bölümü bulunamadı: {root}')
    return [path.name for path in class_dirs(root)]


def timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def model_key(name):
    return ''.join(c if c.isalnum() or c in '._-' else '_' for c in name)


def make_model(name, n_classes, pretrained=False):
    if not timm.is_model(name):
        raise ValueError(f'timm model adı tanınmadı: {name}')
    return timm.create_model(name, pretrained=pretrained, num_classes=n_classes)


def preprocessing_config(model, image_size):
    config = timm.data.resolve_model_data_config(model)
    return {
        'image_size': image_size,
        'mean': list(config['mean']),
        'std': list(config['std']),
        'interpolation': config['interpolation'],
    }


def letterbox_geometry(width, height, size):
    scale = min(size / width, size / height)
    new_width = min(size, max(1, round(width * scale)))
    new_height = min(size, max(1, round(height * scale)))
    return (size - new_width) // 2, (size - new_height) // 2, new_width, new_height


class Letterbox:
    def __init__(self, size, interpolation):
        self.size = size
        self.resample = getattr(Image.Resampling, interpolation.upper(), Image.Resampling.BILINEAR)

    def __call__(self, image):
        left, top, width, height = letterbox_geometry(*image.size, self.size)
        padded = Image.new('RGB', (self.size, self.size))
        padded.paste(image.resize((width, height), self.resample), (left, top))
        return padded


class EndoscopyAugmentation:
    def __init__(self, seed):
        self.pipeline = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=8, translate=(0.03, 0.03), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ])
        self.version = 'torchvision'

    def __call__(self, image):
        return self.pipeline(image)


def make_transform(config, augmentation=None):
    operations = [
        Letterbox(config['image_size'], config['interpolation']),
        transforms.ToTensor(),
        transforms.Normalize(config['mean'], config['std']),
    ]
    if augmentation is not None:
        operations.insert(0, augmentation)
    return transforms.Compose(operations)


class ScanDataset(Dataset):
    def __init__(self, root, classes, transform):
        self.root = Path(root)
        self.transform = transform
        if read_classes(self.root) != classes:
            raise ValueError(f'{self.root} sınıfları model/eğitim sınıflarıyla eşleşmiyor: {classes}')
        self.samples = []
        for label, name in enumerate(classes):
            images = list(iter_scans(self.root / name))
            if not images:
                raise ValueError(f'Sınıf klasöründe görüntü bulunamadı: {self.root / name}')
            self.samples.extend((path, label) for path in images)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(open_rgb(path)), label, path.relative_to(self.root).as_posix()


def make_loader(dataset, batch_size, workers, device, shuffle=False, seed=42):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=device.type == 'cuda', persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


def add_inference_args(parser):
    parser.add_argument('--data', type=Path, default=Path('Dataset'))
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--split', choices=['validation', 'test'], default='test')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0 veya mps')


def load_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = make_model(checkpoint['model'], len(checkpoint['classes']))
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(), checkpoint


def add_example_args(parser):
    add_inference_args(parser)
    parser.add_argument('--checkpoint', required=True, type=Path)
    images = parser.add_mutually_exclusive_group()
    images.add_argument('--image', type=Path, help='Tek bir harici görüntü için isteğe bağlı yol.')
    images.add_argument('--all-images', action='store_true')
    parser.add_argument('--per-class', type=positive_int, default=5)
    parser.add_argument('--seed', type=nonnegative_int, default=42)


def example_paths(args, classes):
    if args.image is not None:
        return [(args.image, None, args.image.name)]
    root = args.data / args.split
    if read_classes(root) != classes:
        raise ValueError(f'{root} sınıfları checkpoint ile eşleşmiyor: {classes}')
    rng = random.Random(args.seed)
    samples = []
    for name in classes:
        paths = list(iter_scans(root / name))
        if not paths:
            raise ValueError(f'Sınıf klasöründe görüntü bulunamadı: {root / name}')
        chosen = paths if args.all_images else sorted(rng.sample(paths, min(args.per_class, len(paths))))
        samples.extend((path, name, path.relative_to(root).as_posix()) for path in chosen)
    return samples


def prediction_row(path, true_label, probabilities, classes):
    predicted = int(np.argmax(probabilities))
    return {
        'image': path, 'true_label': true_label, 'predicted_label': classes[predicted],
        'confidence': float(probabilities[predicted]),
        **{f'prob_{name}': float(prob) for name, prob in zip(classes, probabilities)},
    }
