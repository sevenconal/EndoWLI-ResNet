import argparse
import sys
from pathlib import Path

from image_files import write_csv
from pipeline import model_key, timestamp
from validate import add_validation_args, validate


def select_checkpoints(args):
    if args.checkpoints:
        return list(dict.fromkeys(args.checkpoints))
    root = args.train_dir or args.output / 'train'
    groups = {}
    for path in sorted(root.glob('*/best.pt')):
        parts = path.parent.name.rsplit('_', 2)
        if len(parts) == 3:
            groups.setdefault(parts[0], []).append(path)
    if args.models:
        requested = [model_key(name) for name in dict.fromkeys(args.models)]
        missing = sorted(set(requested) - groups.keys())
        if missing:
            raise ValueError(f'Checkpoint bulunamadı: {", ".join(missing)}')
        groups = {name: groups[name] for name in requested}
    return [path for paths in groups.values() for path in (paths if args.all_runs else paths[-1:])]


def main():
    parser = argparse.ArgumentParser(description='Birden fazla checkpoint değerlendir ve karşılaştırma CSV dosyası üret.')
    add_validation_args(parser)
    parser.add_argument('--train-dir', type=Path, help='Varsayılan: --output altındaki train klasörü.')
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--models', nargs='+')
    choice.add_argument('--checkpoints', type=Path, nargs='+')
    parser.add_argument('--all-runs', action='store_true', help='Her modelin en son koşusu yerine tüm koşular.')
    args = parser.parse_args()
    try:
        checkpoints = select_checkpoints(args)
        if not checkpoints:
            raise ValueError('best.pt bulunamadı. Önce train.py veya train_all.py çalıştırın.')
    except ValueError as error:
        parser.exit(1, f'Hata: {error}\n')

    rows, failed = [], []
    for path in checkpoints:
        try:
            rows.append(validate(args, path))
        except Exception as error:
            failed.append(str(path))
            print(f'Hata [{path}]: {error}', file=sys.stderr, flush=True)
    if rows:
        rows.sort(key=lambda row: (-row['macro_f1'], -row['accuracy'], row['model']))
        table = args.output / 'validation' / f'comparison_{args.split}_{timestamp()}.csv'
        columns = ['model', 'split', 'n_images', 'best_epoch', 'accuracy', 'balanced_accuracy',
                   'macro_f1', 'macro_roc_auc_ovr', 'macro_average_precision_ovr', 'loss']
        columns += [key for key in rows[0] if key not in columns]
        write_csv(table, columns, rows)
        print(f'Karşılaştırma: {table}', flush=True)
    if failed:
        parser.exit(1, f'Değerlendirilemeyen checkpoint sayısı: {len(failed)}\n')


if __name__ == '__main__':
    main()
