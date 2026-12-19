import csv
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def is_scan(path):
    return (
        path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and '_mask' not in path.stem.lower()
        and not path.name.startswith('.')
    )


def iter_scans(root):
    return (
        path for path in sorted(root.rglob('*'))
        if not any(part.startswith('.') for part in path.relative_to(root).parts) and is_scan(path)
    )


def open_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def class_dirs(root):
    return sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith('.'))


def write_csv(path, fieldnames, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
