import argparse

from .inference import main as inference_main
from .train import main as train_main


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the GPT model or generate text from a checkpoint."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("train", add_help=False)
    subparsers.add_parser("infer", add_help=False)
    args, remaining_args = parser.parse_known_args(argv)

    if args.command == "train":
        train_main(remaining_args)
    else:
        inference_main(remaining_args)


if __name__ == "__main__":
    main()
