import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from image_files import class_dirs, iter_scans, open_rgb, write_csv

SPLITS = ('train', 'validation', 'test')
RATIOS = np.array([0.70, 0.15, 0.15])
ENDO_CLASSES = {'EGC', 'HGIN', 'IM&CG', 'LGIN'}


def find_source(root):
    if not root.is_dir() or not ENDO_CLASSES <= {d.name for d in class_dirs(root)}:
        raise ValueError(f'EndoWLI-NBI sinif klasorleri bulunamadi: {root}')
    return root


def patient_ids(csv_path, scans):
    if csv_path is None:
        raise ValueError("Hasta CSV zorunlu.")
    mapping = {}
    with csv_path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if not {'relative_path', 'patient_id'} <= set(reader.fieldnames or []):
            raise ValueError('Hasta CSV başlıkları relative_path,patient_id olmalı.')
        for row in reader:
            name = (row['relative_path'] or '').strip().replace('\\', '/').removeprefix('./')
            patient = (row['patient_id'] or '').strip()
            if not name or not patient or name in mapping:
                raise ValueError(f'Eksik veya tekrarlanan hasta CSV kaydı: {row}')
            mapping[name] = patient
    missing = {name for name, _ in scans} - mapping.keys()
    if missing:
        examples = ', '.join(sorted(missing)[:5])
        raise ValueError(f'{len(missing)} görüntünün hasta kimliği eksik. Örnek: {examples}')
    return mapping


def split_groups(groups, classes, seed, prior=None):
    """Assign groups intact while minimizing deviations from class and total targets."""
    if not groups:
        raise ValueError('Filtreleme sonrası bölünebilir görüntü kalmadı.')
    rng = np.random.default_rng(seed)
    class_index = {name: i for i, name in enumerate(classes)}
    prior = prior or {}
    fixed = np.zeros((len(SPLITS), len(classes)+1))
    assignments = {}
    bins = defaultdict(list)
    for items in groups.values():
        known = {prior[name] for name, _ in items if name in prior}
        if len(known) > 1:
            raise ValueError('Previous patient group spans multiple splits.')
        if known:
            part = known.pop()
            i = SPLITS.index(part)
            for name, label in items:
                fixed[i, class_index[label]] += 1
                fixed[i, -1] += 1
                assignments[name] = part
            continue
        counts = np.bincount([class_index[label] for _, label in items], minlength=len(classes))
        bins[tuple(counts)].append(items)
    if not bins:
        return assignments
    signatures = sorted(bins)
    counts = np.array(signatures, dtype=float)
    counts = np.column_stack((counts, counts.sum(axis=1)))
    capacities = np.array([len(bins[key]) for key in signatures])
    totals = capacities @ counts + fixed.sum(axis=0)
    targets = RATIOS[:, None] * totals - fixed

    # Integer variables count groups per signature and split. Continuous variables
    # capture absolute deviations from the desired class and total image counts.
    n_splits = len(SPLITS)
    n_signatures = len(signatures)
    n_counts = counts.shape[1]
    n_assign = n_splits * n_signatures
    n_dev = n_splits * n_counts
    n_vars = n_assign + 2 * n_dev
    conserve = np.zeros((n_signatures, n_vars))
    balance = np.zeros((n_dev, n_vars))
    for i in range(n_splits):
        columns = slice(i * n_signatures, (i + 1) * n_signatures)
        rows = slice(i * n_counts, (i + 1) * n_counts)
        conserve[:, columns] = np.eye(n_signatures)
        balance[rows, columns] = counts.T
    coverage = balance.reshape(n_splits, n_counts, n_vars)[:, :len(classes), :].reshape(-1, n_vars).copy()
    balance[:, n_assign:n_assign + n_dev] = np.eye(n_dev)
    balance[:, n_assign + n_dev:] = -np.eye(n_dev)
    weights = np.ones(n_counts)
    weights[-1] = 2.0
    objective = np.r_[np.zeros(n_assign), np.tile(weights, 2 * n_splits)]
    solution = milp(
        objective,
        integrality=np.r_[np.ones(n_assign), np.zeros(2 * n_dev)],
        bounds=Bounds(0, np.inf),
        constraints=[
            LinearConstraint(conserve, capacities, capacities),
            LinearConstraint(balance, targets.ravel(), targets.ravel()),
            LinearConstraint(coverage, np.maximum(0, 1-fixed[:, :-1]).ravel(), np.inf),
        ],
        options={'time_limit': 30},
    )
    if solution.x is None:
        raise ValueError('Her sınıfa üç bölümde de yerleştirilebilecek yeterli bağımsız görüntü veya hasta bulunamadı.')
    allocation = solution.x[:n_assign].reshape(n_splits, n_signatures).round().astype(int)
    if (allocation < 0).any() or not np.array_equal(allocation.sum(axis=0), capacities):
        raise RuntimeError('Geçerli bir bölme hesaplanamadı.')
    if (((allocation @ counts) + fixed)[:, :len(classes)] < 1).any():
        raise RuntimeError('Bazı sınıflar üç bölüme dağıtılamadı.')
    for j, key in enumerate(signatures):
        candidates = bins[key]
        order = rng.permutation(len(candidates))
        start = 0
        for split, size in zip(SPLITS, allocation[:, j]):
            for idx in order[start:start + size]:
                for name, _ in candidates[idx]:
                    assignments[name] = split
            start += size
    return assignments


def run(args):
    source = find_source(args.source.resolve())
    output = args.output.resolve()
    if output == source or source in output.parents:
        raise ValueError('Çıktı klasörünü EndoWLI-NBI kaynağının dışında seçin.')
    if output.exists():
        raise FileExistsError(f'{output} zaten var. Farklı bir --output seçin.')
    scans = sorted(
        (p.relative_to(source).as_posix(), folder.name)
        for folder in class_dirs(source) if folder.name in ENDO_CLASSES
        for p in iter_scans(folder)
    )
    patients = patient_ids(args.patient_csv, scans)
    classes = sorted({label for _, label in scans})
    if set(classes) != ENDO_CLASSES:
        raise ValueError('Dort sinif da gerekli.')
    if set(patients) != {name for name, _ in scans}:
        raise ValueError('Hasta CSV ile goruntu listesi tam eslesmiyor.')
    print(f'{len(scans)} goruntu, {len(set(patients.values()))} hasta. Piksel kopyalari denetleniyor...', flush=True)


    by_pixels = defaultdict(list)
    for name, label in scans:
        image = open_rgb(source / name)
        digest = hashlib.sha256(f'{image.width}x{image.height}:'.encode() + image.tobytes()).hexdigest()
        by_pixels[digest].append((name, label))

    # Exact duplicates can link two IDs. Merge those IDs transitively before splitting.
    parents = {patient: patient for patient in patients.values()}

    def representative(patient):
        while parents[patient] != patient:
            parents[patient] = parents[parents[patient]]
            patient = parents[patient]
        return patient

    if patients:
        for records in by_pixels.values():
            first = representative(patients[records[0][0]])
            for name, _ in records[1:]:
                parents[representative(patients[name])] = first

    groups = defaultdict(list)
    manifest = []
    for digest, records in sorted(by_pixels.items()):
        conflict = len({label for _, label in records}) > 1
        for i, (name, label) in enumerate(records):
            status = 'conflicting_labels' if conflict else ('duplicate' if i else 'included')
            if status == 'included':
                key = representative(patients[name]) if patients else digest
                groups[key].append((name, label))
            manifest.append({'relative_path': name, 'class': label, 'status': status, 'pixel_sha256': digest})

    prior = {}
    if args.prior_manifest:
        patient_split = {}
        with args.prior_manifest.open(newline='', encoding='utf-8-sig') as file:
            for row in csv.DictReader(file):
                part = row['split']
                pid = row['patient_id']
                if part not in SPLITS:
                    continue
                if pid not in parents:
                    raise ValueError(f'Unknown previous patient: {pid}')
                key = representative(pid)
                if key in patient_split and patient_split[key] != part:
                    raise ValueError('Previous patient groups overlap.')
                patient_split[key] = part
        prior = {name: patient_split[representative(pid)] for name, pid in patients.items()
                 if representative(pid) in patient_split}
        if not prior:
            raise ValueError('No previous patient assignments found.')
    assignments = split_groups(groups, classes, args.seed, prior)
    # Sample only AFTER assigning whole patient groups to a split.
    # Round-robin across patient IDs favors diverse patients over repeated frames.
    rng = np.random.default_rng(args.seed)
    if args.per_class:
        limits = dict(zip(SPLITS, [args.per_class * 7 // 10, args.per_class * 15 // 100, args.per_class - args.per_class * 7 // 10 - args.per_class * 15 // 100]))
        keep = set()
        for split in SPLITS:
            for label in classes:
                buckets = defaultdict(list)
                for name, cls in scans:
                    if cls == label and assignments.get(name) == split:
                        buckets[patients[name]].append(name)
                keys = sorted(buckets)
                rng.shuffle(keys)
                for key in keys:
                    rng.shuffle(buckets[key])
                chosen = []
                while keys and len(chosen) < limits[split]:
                    active = []
                    for key in keys:
                        chosen.append(buckets[key].pop())
                        if buckets[key]:
                            active.append(key)
                        if len(chosen) == limits[split]:
                            break
                    keys = active
                if len(chosen) != limits[split]:
                    raise ValueError(f'{split}/{label}: {len(chosen)} available, {limits[split]} required. Reduce --per-class or use 0.')
                keep.update(chosen)
        for row in manifest:
            if row['status'] == 'included' and row['relative_path'] not in keep:
                row['status'] = 'not_sampled'
        assignments = {name: split for name, split in assignments.items() if name in keep}
    ids = {split: {patients[name] for name, dest in assignments.items() if dest == split} for split in SPLITS}
    overlaps = {f'{a}_{b}': len(ids[a] & ids[b]) for i,a in enumerate(SPLITS) for b in SPLITS[i+1:]}
    if any(overlaps.values()):
        raise RuntimeError('Hasta sizintisi!')
    summary = {
        'seed': args.seed,
        'unit': 'patient_group' if patients else 'image',
        'ratios': dict(zip(SPLITS, RATIOS.tolist())),
        'raw_images': len(scans),
        'raw_patients': len(set(patients.values())),
        'per_class_target': args.per_class,
        'prior_manifest': str(args.prior_manifest) if args.prior_manifest else None,
        'prior_locked_patients': len({patients[n] for n in prior}),
        'not_sampled': sum(row['status'] == 'not_sampled' for row in manifest),
        'patient_overlaps': overlaps,
        'patient_totals': {split: len(ids[split]) for split in SPLITS},
        'patient_counts': {split: {label: len({patients[name] for name, cls in scans if cls == label and assignments.get(name) == split}) for label in classes} for split in SPLITS},
        'duplicate_images_excluded': sum(row['status'] == 'duplicate' for row in manifest),
        'conflicting_images_excluded': sum(row['status'] == 'conflicting_labels' for row in manifest),
        'counts': {split: dict.fromkeys(classes, 0) for split in SPLITS},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # A failed copy cannot leave a partially populated Dataset directory.
    with TemporaryDirectory(prefix='.endo-split-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'dataset'
        for split in SPLITS:
            for label in classes:
                (staging / split / label).mkdir(parents=True)
        for row in sorted(manifest, key=lambda item: item['relative_path']):
            name = row['relative_path']
            split = assignments.get(name, '')
            row['split'] = split
            row['patient_id'] = patients[name]
            if split:
                summary['counts'][split][row['class']] += 1
                destination = staging / split / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, destination)
        write_csv(staging / 'split_manifest.csv', ['relative_path', 'class', 'status', 'pixel_sha256', 'split', 'patient_id'],
                  sorted(manifest, key=lambda item: item['relative_path']))
        if any(summary['counts'][part][label] < 20 for part in ('validation', 'test') for label in classes):
            raise ValueError('Validation/test sinif basina en az 20 goruntu olmali.')
        (staging / 'split_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'Dataset: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='EndoWLI-NBI görüntülerini %70 train / %15 validation / %15 test ayır.')
    parser.add_argument('--source', type=Path, default=Path('EndoWLI-NBI'))
    parser.add_argument('--output', type=Path, default=Path('Dataset'))
    parser.add_argument('--per-class', type=int, default=0, help='Toplam sinif basina hedef; 0 tum veri.')
    parser.add_argument('--patient-csv', required=True, type=Path, help='İsteğe bağlı: relative_path,patient_id')
    parser.add_argument('--prior-manifest', type=Path, help='Keep previous patient assignments fixed.')
    parser.add_argument('--seed', type=int, default=42)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'Hata: {error}\n')
