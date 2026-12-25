import argparse
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataloader import (
    build_pretrain_datasets,
    build_shard_datasets,
    discover_bin_shards,
    parse_mix_weights,
)
from .env import (
    PROJECT_DIR,
    env_bool,
    env_float,
    env_int,
    env_optional_int,
    env_path,
    env_str,
    load_dotenv,
)
from .llm_architecture import GPTModel
from .tokenizer import BPETokennizer, UTF8ByteTokenizer


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_tokenizer(name: str):
    if name == "utf8-byte-v1":
        return UTF8ByteTokenizer(), "utf8-byte-v1", UTF8ByteTokenizer.vocab_size
    if name == "gpt2":
        try:
            tok = BPETokennizer.get_tokenizer("gpt2")
        except ImportError as exc:
            raise ImportError(
                "GPT-2 BPE tokenizer requires `tiktoken`. Install it with "
                "`pip install tiktoken` (or `uv sync --extra experiments`), "
                "or set LLM_TOKENIZER=utf8-byte-v1."
            ) from exc
        return tok, "gpt2", tok.n_vocab
    raise ValueError(f"Unsupported tokenizer: {name}")


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Apply weight decay only to 2D+ weight tensors, not biases or norms."""
    decay_params = []
    no_decay_params = []
    seen_ids = set()
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def get_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    min_lr = max_lr * min_lr_ratio
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if total_steps <= warmup_steps:
        return max_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def evaluate(model, data_loader, device, amp_ctx, max_batches=None) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch_index, (inputs, targets) in enumerate(data_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            with amp_ctx():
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


def parse_args(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Pretrain a small GPT language model from a UTF-8 corpus directory."
    )
    parser.add_argument(
        "--corpus",
        "--text",
        dest="corpus",
        type=Path,
        default=env_path("LLM_CORPUS_DIR", PROJECT_DIR / "data" / "pretrain"),
        help="Training corpus directory or .txt file (env: LLM_CORPUS_DIR)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=env_path(
            "LLM_CHECKPOINT", PROJECT_DIR / "checkpoints" / "gpt-small.pt"
        ),
        help="Output checkpoint path (env: LLM_CHECKPOINT)",
    )
    parser.add_argument(
        "--tokenizer",
        choices=("gpt2", "utf8-byte-v1"),
        default=env_str("LLM_TOKENIZER", "gpt2"),
        help="Tokenizer type (env: LLM_TOKENIZER, default: gpt2)",
    )
    parser.add_argument("--epochs", type=int, default=env_int("LLM_EPOCHS", 5))
    parser.add_argument(
        "--batch-size", type=int, default=env_int("LLM_BATCH_SIZE", 4)
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=env_int("LLM_GRAD_ACCUM_STEPS", 1),
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=env_int("LLM_CONTEXT_LENGTH", 128),
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=env_optional_int("LLM_STRIDE", None),
        help="Sliding window stride (default: context_length // 2)",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=env_int("LLM_EMBEDDING_DIM", 128),
    )
    parser.add_argument("--heads", type=int, default=env_int("LLM_HEADS", 4))
    parser.add_argument("--layers", type=int, default=env_int("LLM_LAYERS", 4))
    parser.add_argument(
        "--dropout", type=float, default=env_float("LLM_DROPOUT", 0.1)
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=env_float("LLM_LEARNING_RATE", 3e-4),
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=env_float("LLM_WEIGHT_DECAY", 0.1),
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=env_float("LLM_WARMUP_RATIO", 0.05),
    )
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=env_float("LLM_MIN_LR_RATIO", 0.1),
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=env_float("LLM_GRAD_CLIP", 1.0),
    )
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=env_float("LLM_VALIDATION_RATIO", 0.1),
    )
    parser.add_argument(
        "--mix-weights",
        default=env_str("LLM_MIX_WEIGHTS", ""),
        help="Optional per-source mixing weights, e.g. 'stories:0.7,wiki:0.3'",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=env_optional_int("LLM_MAX_BATCHES", None),
        help="Optional per-epoch batch limit for quick smoke runs (env: LLM_MAX_BATCHES)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=env_optional_int("LLM_MAX_STEPS", None),
        help="Optional global optimizer step limit for large shard corpora (env: LLM_MAX_STEPS)",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=env_optional_int("LLM_SAVE_INTERVAL", None),
        help="Optional step interval to evaluate and save checkpoints mid-epoch (env: LLM_SAVE_INTERVAL)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=env_bool("LLM_RESUME", True),
        help="Auto-resume from .latest.pt if present and config matches (env: LLM_RESUME)",
    )
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=env_int("LLM_EVAL_BATCHES", 50),
        help="Max validation batches per evaluation (env: LLM_EVAL_BATCHES)",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=env_int("LLM_LOG_INTERVAL", 50),
        help="Print training progress every N optimizer steps (env: LLM_LOG_INTERVAL)",
    )
    parser.add_argument("--seed", type=int, default=env_int("LLM_SEED", 123))
    parser.add_argument(
        "--swanlab",
        action=argparse.BooleanOptionalAction,
        default=env_bool("LLM_SWANLAB_ENABLED", True),
        help="Enable SwanLab training visualization (env: LLM_SWANLAB_ENABLED)",
    )
    parser.add_argument(
        "--swanlab-project",
        default=env_str("LLM_SWANLAB_PROJECT", "Build-LLM-From-Zero"),
        help="SwanLab project name (env: LLM_SWANLAB_PROJECT)",
    )
    parser.add_argument(
        "--swanlab-run-name",
        default=env_str("LLM_SWANLAB_RUN_NAME", ""),
        help="Optional SwanLab run name (env: LLM_SWANLAB_RUN_NAME)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default=env_str("LLM_DEVICE", "auto"),
    )
    args = parser.parse_args(argv)

    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum_steps < 1:
        parser.error("--epochs, --batch-size, and --grad-accum-steps must be positive")
    if args.context_length < 1 or args.embedding_dim < 1 or args.layers < 1:
        parser.error("model dimensions must be positive")
    if args.heads < 1 or args.embedding_dim % args.heads != 0:
        parser.error("--embedding-dim must be divisible by --heads")
    if args.stride is not None and args.stride < 1:
        parser.error("--stride must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if not 0 < args.validation_ratio < 1:
        parser.error("--validation-ratio must be between 0 and 1")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.save_interval is not None and args.save_interval < 1:
        parser.error("--save-interval must be positive")
    return args


def _init_swanlab(args, config: dict, total_params: int, tokenizer_name: str, stride: int, total_steps: int):
    if not args.swanlab:
        return None
    try:
        import swanlab
    except ImportError:
        print("SwanLab not installed; skipping visualization (`pip install swanlab`).", flush=True)
        return None

    api_key = os.environ.get("SWANLAB_API_KEY", "").strip()
    if api_key:
        swanlab.login(api_key=api_key, save=False)

    run_config = {
        **config,
        "tokenizer": tokenizer_name,
        "total_params": total_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "stride": stride,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "min_lr_ratio": args.min_lr_ratio,
        "grad_clip": args.grad_clip,
        "total_steps": total_steps,
    }
    init_kwargs = {
        "project": args.swanlab_project,
        "config": run_config,
    }
    if args.swanlab_run_name:
        init_kwargs["experiment_name"] = args.swanlab_run_name
    if not api_key:
        init_kwargs["mode"] = "local"
        print("SWANLAB_API_KEY not set; running SwanLab in local mode.", flush=True)

    return swanlab.init(**init_kwargs)


def _save_checkpoint(
    output_path: Path,
    model: GPTModel,
    config: dict,
    tokenizer_name: str,
    corpus: Path,
    epochs: int,
    seed: int,
    best_val_loss: float,
    optimizer: torch.optim.Optimizer | None = None,
    global_step: int = 0,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "config": config,
        "model_state_dict": model.state_dict(),
        "tokenizer": tokenizer_name,
        "training": {
            "corpus": str(corpus.resolve()),
            "epochs": epochs,
            "seed": seed,
            "best_val_loss": best_val_loss,
            "global_step": global_step,
        },
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, output_path)


def main(argv=None):
    args = parse_args(argv)
    tokenizer, tokenizer_name, vocab_size = get_tokenizer(args.tokenizer)
    stride = args.stride if args.stride is not None else max(1, args.context_length // 2)
    mix_weights = parse_mix_weights(args.mix_weights)

    config = {
        "vocab_size": vocab_size,
        "context_length": args.context_length,
        "emb_dim": args.embedding_dim,
        "n_heads": args.heads,
        "n_layers": args.layers,
        "drop_rate": args.dropout,
        "qkv_bias": False,
    }

    shard_paths = discover_bin_shards(args.corpus)
    if shard_paths:
        print(
            f"Loading {len(shard_paths)} uint16 .bin shard(s) from {args.corpus}...",
            flush=True,
        )
        train_dataset, validation_dataset, source_stats = build_shard_datasets(
            shard_paths=shard_paths,
            context_length=args.context_length,
            stride=stride,
            validation_ratio=args.validation_ratio,
            mix_weights=mix_weights,
            seed=args.seed,
        )
    else:
        print(f"Tokenizing corpus from {args.corpus} ({tokenizer_name})...", flush=True)
        train_dataset, validation_dataset, source_stats = build_pretrain_datasets(
            corpus_path=args.corpus,
            tokenizer=tokenizer,
            context_length=args.context_length,
            stride=stride,
            validation_ratio=args.validation_ratio,
            mix_weights=mix_weights,
            seed=args.seed,
        )

    device = choose_device(args.device)
    pin_mem = device.type == "cuda"
    torch.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=pin_mem,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=pin_mem,
    )
    model = GPTModel(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    optimizer = build_optimizer(model, args.learning_rate, args.weight_decay)

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    def amp_ctx():
        if use_amp:
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return nullcontext()

    batches_per_epoch = (
        min(len(train_loader), args.max_batches)
        if args.max_batches is not None
        else len(train_loader)
    )
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / args.grad_accum_steps))
    if args.max_steps is not None:
        total_steps = args.max_steps
        max_epochs = max(1, math.ceil(total_steps / steps_per_epoch))
    else:
        total_steps = args.epochs * steps_per_epoch
        max_epochs = args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    print(
        f"Device: {device} | Tokenizer: {tokenizer_name} "
        f"| Params: {total_params / 1e6:.2f}M"
    )
    for stat in source_stats:
        print(
            f"  Source [{stat['source']}]: {stat['files']} file(s), "
            f"{stat['tokens']:,} tokens"
        )
    print(
        f"Total sequences -> train: {len(train_dataset):,} | "
        f"val: {len(validation_dataset):,} | stride: {stride}"
    )

    global_step = 0
    best_val_loss = float("inf")
    latest_path = args.output.with_suffix(".latest.pt")
    if args.resume and latest_path.is_file():
        try:
            ckpt = torch.load(latest_path, map_location=device, weights_only=True)
            if isinstance(ckpt, dict) and ckpt.get("config") == config:
                model.load_state_dict(ckpt["model_state_dict"])
                if "optimizer_state_dict" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                training_meta = ckpt.get("training", {})
                global_step = int(training_meta.get("global_step", 0))
                best_val_loss = float(training_meta.get("best_val_loss", float("inf")))
                print(
                    f"Resumed from {latest_path} at step {global_step} "
                    f"(best_val_loss: {best_val_loss:.4f})",
                    flush=True,
                )
            else:
                print(
                    f"Config changed; ignoring resume checkpoint {latest_path}.",
                    flush=True,
                )
        except Exception as exc:
            print(f"Could not resume from {latest_path}: {exc}", flush=True)

    eval_limit = (
        min(args.eval_batches, args.max_batches)
        if args.max_batches is not None
        else args.eval_batches
    )
    stop_training = global_step >= total_steps
    swanlab_run = _init_swanlab(
        args, config, total_params, tokenizer_name, stride, total_steps
    )
    print("Starting training loop...", flush=True)

    try:
        for epoch in range(max_epochs):
            if stop_training:
                break
            model.train()
            total_loss = 0.0
            log_loss = 0.0
            log_batches = 0
            log_tokens = 0
            log_start = time.time()
            batches = 0
            optimizer.zero_grad(set_to_none=True)

            for batch_index, (inputs, targets) in enumerate(train_loader):
                if args.max_batches is not None and batch_index >= args.max_batches:
                    break
                if epoch == 0 and batch_index == 0:
                    print("First batch loaded, running step 1...", flush=True)
                inputs = inputs.to(device, non_blocking=pin_mem)
                targets = targets.to(device, non_blocking=pin_mem)

                with amp_ctx():
                    logits = model(inputs)
                    loss = torch.nn.functional.cross_entropy(
                        logits.flatten(0, 1),
                        targets.flatten(),
                    )
                    scaled_loss = loss / args.grad_accum_steps

                scaler.scale(scaled_loss).backward()
                loss_val = loss.item()
                total_loss += loss_val
                log_loss += loss_val
                log_batches += 1
                log_tokens += inputs.numel()
                batches += 1

                is_last_batch = (batch_index + 1) == batches_per_epoch
                if (batch_index + 1) % args.grad_accum_steps == 0 or is_last_batch:
                    lr = get_lr(
                        global_step,
                        total_steps,
                        args.learning_rate,
                        warmup_steps,
                        args.min_lr_ratio,
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = lr

                    if args.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    if args.log_interval > 0 and (
                        global_step == 1
                        or global_step % args.log_interval == 0
                        or is_last_batch
                    ):
                        elapsed = max(1e-6, time.time() - log_start)
                        tok_per_sec = log_tokens / elapsed
                        avg_log_loss = log_loss / log_batches
                        print(
                            f"  Epoch {epoch + 1}/{max_epochs} | "
                            f"step {global_step}/{total_steps} | "
                            f"lr: {lr:.2e} | "
                            f"loss: {avg_log_loss:.4f} | "
                            f"{tok_per_sec / 1000:.1f}k tok/s",
                            flush=True,
                        )
                        if swanlab_run is not None:
                            swanlab_run.log(
                                {
                                    "train/loss": avg_log_loss,
                                    "train/lr": lr,
                                    "train/tok_per_sec": tok_per_sec,
                                },
                                step=global_step,
                            )
                        log_loss = 0.0
                        log_batches = 0
                        log_tokens = 0
                        log_start = time.time()

                    if args.save_interval and global_step % args.save_interval == 0:
                        mid_val_loss = evaluate(
                            model, validation_loader, device, amp_ctx, eval_limit
                        )
                        model.train()
                        mid_tag = ""
                        if mid_val_loss < best_val_loss:
                            best_val_loss = mid_val_loss
                            _save_checkpoint(
                                args.output,
                                model,
                                config,
                                tokenizer_name,
                                args.corpus,
                                args.epochs,
                                args.seed,
                                best_val_loss,
                                optimizer=optimizer,
                                global_step=global_step,
                            )
                            mid_tag = " [saved best]"
                        _save_checkpoint(
                            latest_path,
                            model,
                            config,
                            tokenizer_name,
                            args.corpus,
                            args.epochs,
                            args.seed,
                            best_val_loss,
                            optimizer=optimizer,
                            global_step=global_step,
                        )
                        if swanlab_run is not None:
                            swanlab_run.log(
                                {
                                    "val/loss": mid_val_loss,
                                    "val/best_loss": best_val_loss,
                                },
                                step=global_step,
                            )
                        print(
                            f"  [Eval step {global_step}] val loss: {mid_val_loss:.4f}{mid_tag} [saved latest]",
                            flush=True,
                        )

                    if args.max_steps is not None and global_step >= args.max_steps:
                        stop_training = True
                        break

            if batches == 0:
                raise ValueError("No training batches were produced.")

            validation_loss = evaluate(
                model, validation_loader, device, amp_ctx, eval_limit
            )
            improved = ""
            if validation_loss < best_val_loss:
                best_val_loss = validation_loss
                _save_checkpoint(
                    args.output,
                    model,
                    config,
                    tokenizer_name,
                    args.corpus,
                    args.epochs,
                    args.seed,
                    best_val_loss,
                    optimizer=optimizer,
                    global_step=global_step,
                )
                improved = " [saved best]"
            _save_checkpoint(
                latest_path,
                model,
                config,
                tokenizer_name,
                args.corpus,
                args.epochs,
                args.seed,
                best_val_loss,
                optimizer=optimizer,
                global_step=global_step,
            )

            if swanlab_run is not None:
                swanlab_run.log(
                    {
                        "val/loss": validation_loss,
                        "val/best_loss": best_val_loss,
                        "epoch": epoch + 1,
                    },
                    step=global_step,
                )

            print(
                f"Epoch {epoch + 1}/{max_epochs} | "
                f"lr: {optimizer.param_groups[0]['lr']:.2e} | "
                f"train loss: {total_loss / batches:.4f} | "
                f"val loss: {validation_loss:.4f}{improved}"
            )
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()

    print(f"Best checkpoint saved to: {args.output} (val loss: {best_val_loss:.4f})")


if __name__ == "__main__":
    main()
