import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataloader import GPTDatasetV1
from .env import (
    PROJECT_DIR,
    env_float,
    env_int,
    env_optional_int,
    env_path,
    env_str,
    load_dotenv,
)
from .llm_architecture import GPTModel
from .tokenizer import UTF8ByteTokenizer


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(model, data_loader, device, max_batches=None) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch_index, (inputs, targets) in enumerate(data_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1),
                targets.flatten(),
            )
            total_loss += loss.item()
            batches += 1
    if batches == 0:
        raise ValueError("No batches available for evaluation.")
    return total_loss / batches


def load_corpus(corpus_path: Path) -> tuple[str, int]:
    """Load training text from a single .txt file or all .txt files in a directory."""
    if corpus_path.is_file():
        content = corpus_path.read_text(encoding="utf-8").strip()
        if not content:
            raise ValueError(f"Training text is empty: {corpus_path}")
        return content, 1

    if corpus_path.is_dir():
        txt_files = sorted(p for p in corpus_path.rglob("*.txt") if p.is_file())
        if not txt_files:
            raise FileNotFoundError(
                f"No .txt files found in corpus directory: {corpus_path}"
            )
        parts = []
        for file_path in txt_files:
            content = file_path.read_text(encoding="utf-8").strip()
            if content:
                parts.append(content)
        if not parts:
            raise ValueError(
                f"All .txt files in corpus directory are empty: {corpus_path}"
            )
        return "\n\n".join(parts), len(parts)

    raise FileNotFoundError(f"Training corpus not found: {corpus_path}")


def parse_args(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Train a small GPT language model from UTF-8 text files."
    )
    parser.add_argument(
        "--corpus",
        "--text",
        dest="corpus",
        type=Path,
        default=env_path("LLM_CORPUS_DIR", PROJECT_DIR / "data" / "pretrain"),
        help="Training corpus directory or .txt file (env: LLM_CORPUS_DIR, default: data/pretrain)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=env_path(
            "LLM_CHECKPOINT", PROJECT_DIR / "checkpoints" / "gpt-small.pt"
        ),
        help="Output checkpoint path (env: LLM_CHECKPOINT)",
    )
    parser.add_argument("--epochs", type=int, default=env_int("LLM_EPOCHS", 5))
    parser.add_argument(
        "--batch-size", type=int, default=env_int("LLM_BATCH_SIZE", 4)
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=env_int("LLM_CONTEXT_LENGTH", 128),
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=env_int("LLM_EMBEDDING_DIM", 128),
    )
    parser.add_argument("--heads", type=int, default=env_int("LLM_HEADS", 4))
    parser.add_argument("--layers", type=int, default=env_int("LLM_LAYERS", 4))
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=env_float("LLM_LEARNING_RATE", 3e-4),
    )
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=env_float("LLM_VALIDATION_RATIO", 0.1),
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=env_optional_int("LLM_MAX_BATCHES", None),
        help="Optional per-epoch batch limit for quick smoke runs (env: LLM_MAX_BATCHES)",
    )
    parser.add_argument("--seed", type=int, default=env_int("LLM_SEED", 123))
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default=env_str("LLM_DEVICE", "auto"),
    )
    args = parser.parse_args(argv)

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.context_length < 1 or args.embedding_dim < 1 or args.layers < 1:
        parser.error("model dimensions must be positive")
    if args.heads < 1 or args.embedding_dim % args.heads != 0:
        parser.error("--embedding-dim must be divisible by --heads")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if not 0 < args.validation_ratio < 1:
        parser.error("--validation-ratio must be between 0 and 1")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    text, file_count = load_corpus(args.corpus)
    split_at = int(len(text) * (1 - args.validation_ratio))
    train_text, validation_text = text[:split_at], text[split_at:]
    tokenizer = UTF8ByteTokenizer()
    config = {
        "vocab_size": tokenizer.vocab_size,
        "context_length": args.context_length,
        "emb_dim": args.embedding_dim,
        "n_heads": args.heads,
        "n_layers": args.layers,
        "drop_rate": 0.1,
        "qkv_bias": False,
    }

    train_dataset = GPTDatasetV1(
        train_text, tokenizer, args.context_length, args.context_length
    )
    validation_dataset = GPTDatasetV1(
        validation_text, tokenizer, args.context_length, args.context_length
    )
    if not len(train_dataset) or not len(validation_dataset):
        raise ValueError(
            "Training and validation splits must each contain at least "
            f"{args.context_length + 1} GPT-2 tokens. Use a smaller "
            "--context-length or a larger text file."
        )

    torch.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )
    device = choose_device(args.device)
    model = GPTModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(f"Device: {device}")
    print(f"Corpus: {args.corpus} ({file_count} .txt file(s), {len(text)} chars)")
    print(
        f"Training sequences: {len(train_dataset)} | "
        f"Validation sequences: {len(validation_dataset)}"
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        batches = 0
        for batch_index, (inputs, targets) in enumerate(train_loader):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1),
                targets.flatten(),
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1

        if batches == 0:
            raise ValueError("No training batches were produced.")
        validation_loss = evaluate(
            model, validation_loader, device, args.max_batches
        )
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train loss: {total_loss / batches:.4f} | "
            f"validation loss: {validation_loss:.4f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "config": config,
            "model_state_dict": model.state_dict(),
            "tokenizer": "utf8-byte-v1",
            "training": {
                "corpus": str(args.corpus.resolve()),
                "file_count": file_count,
                "epochs": args.epochs,
                "seed": args.seed,
            },
        },
        args.output,
    )
    print(f"Checkpoint saved to: {args.output}")


if __name__ == "__main__":
    main()
