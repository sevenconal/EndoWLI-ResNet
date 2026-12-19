import argparse
from pipeline import MODEL_NAMES
from train import add_train_args, train


def main():
    parser = argparse.ArgumentParser(description='Train models with identical settings; stop on first error.')
    add_train_args(parser)
    parser.add_argument('--models', nargs='+', default=MODEL_NAMES)
    args = parser.parse_args()
    for model in dict.fromkeys(args.models):
        try:
            train(args, model)
        except Exception as error:
            parser.exit(1, f'Hata [{model}]: {error}\nRemaining models not started.\n')


if __name__ == '__main__':
    main()
