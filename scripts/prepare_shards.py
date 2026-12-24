import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm.tokenizer import BPETokennizer

# Preset high-quality public pretraining datasets on Hugging Face
PRESET_DATASETS = {
    "fineweb-edu": {
        "path": "HuggingFaceFW/fineweb-edu",
        "name": "default",
        "split": "train",
        "text_column": "text",
    },
    "fineweb-edu-10bt": {
        "path": "HuggingFaceFW/fineweb-edu",
        "name": "sample-10BT",
        "split": "train",
        "text_column": "text",
    },
    "tinystories": {
        "path": "roneneldan/TinyStories",
        "name": None,
        "split": "train",
        "text_column": "text",
    },
    "wikitext": {
        "path": "Salesforce/wikitext",
        "name": "wikitext-103-raw-v1",
        "split": "train",
        "text_column": "text",
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Stream Hugging Face datasets into uint16 .bin token shards for low-RAM pretraining."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root corpus directory (shards saved under <output-dir>/<source>/)",
    )
    parser.add_argument(
        "--source",
        choices=tuple(PRESET_DATASETS.keys()),
        default="fineweb-edu-10bt",
        help="Preset dataset source to stream",
    )
    parser.add_argument(
        "--target-gb",
        type=float,
        default=10.0,
        help="Target .bin shard size in GB for this source (e.g. 10, 100, or 1024 for 1TB)",
    )
    parser.add_argument(
        "--shard-mb",
        type=int,
        default=100,
        help="Size of each .bin shard in MB (default: 100 MB = 50M uint16 tokens)",
    )
    return parser.parse_args(argv)


def _flush_shard(path: Path, buf: list[int]) -> int:
    arr = np.asarray(buf, dtype=np.uint16)
    arr.tofile(path)
    return len(arr)


def main(argv=None):
    args = parse_args(argv)
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Streaming dataset download requires `datasets`. Install with `pip install datasets`."
        ) from exc

    spec = PRESET_DATASETS[args.source]
    source_dir = args.output_dir / args.source
    source_dir.mkdir(parents=True, exist_ok=True)

    target_bytes = int(args.target_gb * (1024 ** 3))
    tokens_per_shard = (args.shard_mb * (1024 ** 2)) // 2  # uint16 = 2 bytes

    existing_shards = sorted(source_dir.glob("shard_*.bin"))
    existing_bytes = sum(p.stat().st_size for p in existing_shards)
    if existing_bytes >= target_bytes:
        print(
            f"[{args.source}] Already has {existing_bytes / (1024 ** 3):.2f} GB "
            f"(>= {args.target_gb:.2f} GB) in {source_dir}, skipping."
        )
        return

    tokenizer = BPETokennizer.get_tokenizer("gpt2")
    eot = tokenizer.eot_token

    print(
        f"Streaming {spec['path']} ({spec['name'] or 'default'}) -> {source_dir} | "
        f"existing: {existing_bytes / (1024 ** 3):.2f} GB | target: {args.target_gb:.2f} GB",
        flush=True,
    )

    ds = load_dataset(
        spec["path"],
        name=spec["name"],
        split=spec["split"],
        streaming=True,
    )

    shard_idx = len(existing_shards)
    written_bytes = existing_bytes
    buffer: list[int] = []
    docs_seen = 0
    start_time = time.time()

    for row in ds:
        text = (row.get(spec["text_column"]) or "").strip()
        if not text:
            continue
        tokens = tokenizer.encode_ordinary(text)
        if not tokens:
            continue
        buffer.extend(tokens)
        buffer.append(eot)
        docs_seen += 1

        while len(buffer) >= tokens_per_shard:
            shard_tokens = buffer[:tokens_per_shard]
            buffer = buffer[tokens_per_shard:]
            shard_path = source_dir / f"shard_{shard_idx:05d}.bin"
            count = _flush_shard(shard_path, shard_tokens)
            written_bytes += count * 2
            shard_idx += 1

            elapsed = max(1e-6, time.time() - start_time)
            gb_done = written_bytes / (1024 ** 3)
            print(
                f"  [{args.source}] Wrote {shard_path.name} ({count:,} tokens) | "
                f"total: {gb_done:.2f}/{args.target_gb:.2f} GB | "
                f"docs: {docs_seen:,} | elapsed: {elapsed / 60:.1f}m",
                flush=True,
            )
            if written_bytes >= target_bytes:
                break

        if written_bytes >= target_bytes:
            break

    if buffer and written_bytes < target_bytes:
        shard_path = source_dir / f"shard_{shard_idx:05d}.bin"
        count = _flush_shard(shard_path, buffer)
        written_bytes += count * 2
        print(
            f"  [{args.source}] Wrote final {shard_path.name} ({count:,} tokens) | "
            f"total: {written_bytes / (1024 ** 3):.2f} GB",
            flush=True,
        )

    print(
        f"[{args.source}] Done! Total size: {written_bytes / (1024 ** 3):.2f} GB "
        f"({written_bytes // 2:,} tokens).",
        flush=True,
    )


if __name__ == "__main__":
    main()
