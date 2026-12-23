import argparse
from pathlib import Path

import torch

from .env import (
    PROJECT_DIR,
    env_float,
    env_int,
    env_path,
    env_str,
    load_dotenv,
)
from .llm_architecture import GPTModel, generate
from .tokenizer import BPETokennizer, UTF8ByteTokenizer, token_ids_to_text
from .train import choose_device


def parse_args(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Generate text using a checkpoint created by train.py."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=env_path(
            "LLM_CHECKPOINT", PROJECT_DIR / "checkpoints" / "gpt-small.pt"
        ),
        help="Checkpoint produced by train.py (env: LLM_CHECKPOINT)",
    )
    parser.add_argument(
        "--prompt",
        default=env_str("LLM_PROMPT", "Once upon a time"),
        help="Text prompt (env: LLM_PROMPT)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=env_int("LLM_MAX_NEW_TOKENS", 100),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=env_float("LLM_TEMPERATURE", 0.8),
    )
    parser.add_argument("--top-k", type=int, default=env_int("LLM_TOP_K", 40))
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default=env_str("LLM_DEVICE", "auto"),
    )
    args = parser.parse_args(argv)
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be non-negative")
    if args.temperature < 0:
        parser.error("--temperature must be non-negative")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. Run train.py first."
        )

    device = choose_device(args.device)
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )
    if not isinstance(checkpoint, dict) or not {
        "config",
        "model_state_dict",
    }.issubset(checkpoint):
        raise ValueError(
            f"Unsupported checkpoint format: {args.checkpoint}"
        )

    tokenizer_name = checkpoint.get("tokenizer", "gpt2")
    if tokenizer_name == "utf8-byte-v1":
        tokenizer = UTF8ByteTokenizer()
    elif tokenizer_name == "gpt2":
        tokenizer = BPETokennizer.get_tokenizer()
    else:
        raise ValueError(f"Unsupported checkpoint tokenizer: {tokenizer_name}")
    model = GPTModel(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    input_ids = torch.tensor(
        tokenizer.encode(args.prompt), dtype=torch.long
    ).unsqueeze(0).to(device)
    with torch.inference_mode():
        output_ids = generate(
            model=model,
            idx=input_ids,
            max_new_tokens=args.max_new_tokens,
            context_size=checkpoint["config"]["context_length"],
            temperature=args.temperature,
            top_k=args.top_k,
            eos_id=tokenizer.eot_token,
        )

    generated_ids = output_ids[0].tolist()
    if generated_ids and generated_ids[-1] == tokenizer.eot_token:
        generated_ids.pop()
    print(token_ids_to_text(torch.tensor(generated_ids), tokenizer))


if __name__ == "__main__":
    main()
