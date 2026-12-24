# Listing 2.5 A dataset for batched inputs and targets
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class GPTDatasetV1(Dataset):
    def __init__(self, txt: str, tokenizer, max_length: int, stride:int):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)                                #A

        for i in range(0, len(token_ids) - max_length, stride):          #B
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):                                                     #C
            return len(self.input_ids)

    def __getitem__(self, idx):                                            #D
            return self.input_ids[idx], self.target_ids[idx]

    @classmethod
    # Listing 2.6 A data loader to generate batches with input-with pairs
    def create_dataloader_v1(cls, 
                        txt: str, 
                        batch_size: int=4, 
                        max_length: int=256,
                        stride: int=128, 
                        shuffle=True, 
                        drop_last=True, 
                        num_workers=0):
        from .tokenizer import BPETokennizer
        tokenizer = BPETokennizer.get_tokenizer("gpt2")                       #A
        dataset = cls(txt, tokenizer, max_length, stride)      #B
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,                                        #C
            num_workers=num_workers                                               #D
        )

        return dataloader

#A 初始化分词器
#B 创建GPTDatasetV1类
#C drop_last=True会在最后一批次小于指定的batch_size时丢弃该批次，以防止训练期间的损失峰值
#D 用于预处理的CPU进程数量
#A 将整个文本进行分词
#B 使用滑动窗口将书籍分块为最大长度的重叠序列。
#C 返回数据集的总行数
#D 从数据集中返回指定行



class TokenChunkDataset(Dataset):
    """Memory-efficient dataset slicing chunks on the fly from flat 1D token tensors."""

    def __init__(
        self,
        source_tensors: list[torch.Tensor],
        offsets: torch.Tensor,
        context_length: int,
    ):
        self.source_tensors = source_tensors
        self.offsets = offsets
        self.context_length = context_length

    def __len__(self):
        return self.offsets.shape[0]

    def __getitem__(self, idx):
        src_id = int(self.offsets[idx, 0].item())
        start = int(self.offsets[idx, 1].item())
        seq = self.source_tensors[src_id][start : start + self.context_length + 1].to(
            torch.long
        )
        return seq[:-1], seq[1:]


def _encode_files_to_tokens(files: list[Path], tokenizer) -> list[int]:
    tokens: list[int] = []
    eot = getattr(tokenizer, "eot_token", None)
    for file_path in files:
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        encoded = tokenizer.encode(text)
        if not encoded:
            continue
        tokens.extend(encoded)
        if eot is not None:
            tokens.append(eot)
    return tokens


def _chunk_offsets(
    num_tokens: int, context_length: int, stride: int
) -> list[int]:
    if num_tokens <= context_length:
        return []
    return list(range(0, num_tokens - context_length, stride))


def parse_mix_weights(raw: str | None) -> dict[str, float]:
    """Parse 'sourceA:0.7,sourceB:0.3' into normalized weights."""
    if not raw or not raw.strip():
        return {}
    weights: dict[str, float] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        name, val = part.split(":", 1)
        weight = float(val.strip())
        if weight > 0:
            weights[name.strip()] = weight
    return weights


def _discover_sources(corpus_path: Path) -> dict[str, list[Path]]:
    if corpus_path.is_file():
        return {corpus_path.stem: [corpus_path]}
    if not corpus_path.is_dir():
        raise FileNotFoundError(f"Training corpus not found: {corpus_path}")

    sources: dict[str, list[Path]] = {}
    root_txts = sorted(p for p in corpus_path.glob("*.txt") if p.is_file())
    if root_txts:
        sources["default"] = root_txts

    for subdir in sorted(p for p in corpus_path.iterdir() if p.is_dir()):
        sub_txts = sorted(p for p in subdir.rglob("*.txt") if p.is_file())
        if sub_txts:
            sources[subdir.name] = sub_txts

    if not sources:
        raise FileNotFoundError(
            f"No .txt files found in corpus directory: {corpus_path}"
        )
    return sources


def build_pretrain_datasets(
    corpus_path: Path,
    tokenizer,
    context_length: int,
    stride: int,
    validation_ratio: float,
    mix_weights: dict[str, float] | None = None,
    seed: int = 123,
) -> tuple[TokenChunkDataset, TokenChunkDataset, list[dict]]:
    """Build train/validation datasets with per-source splitting and optional data mixing."""
    sources = _discover_sources(corpus_path)
    train_tensors: list[torch.Tensor] = []
    val_tensors: list[torch.Tensor] = []
    per_source_train: dict[str, list[tuple[int, int]]] = {}
    val_pairs: list[tuple[int, int]] = []
    stats: list[dict] = []

    for name, files in sources.items():
        tokens = _encode_files_to_tokens(files, tokenizer)
        if len(tokens) < context_length + 2:
            continue
        split_at = int(len(tokens) * (1 - validation_ratio))
        train_tokens = tokens[:split_at]
        val_tokens = tokens[split_at:]

        train_starts = _chunk_offsets(len(train_tokens), context_length, stride)
        val_starts = _chunk_offsets(len(val_tokens), context_length, context_length)
        if not train_starts:
            continue

        train_src_id = len(train_tensors)
        train_tensors.append(torch.tensor(train_tokens, dtype=torch.int32))
        per_source_train[name] = [(train_src_id, s) for s in train_starts]

        if val_starts:
            val_src_id = len(val_tensors)
            val_tensors.append(torch.tensor(val_tokens, dtype=torch.int32))
            val_pairs.extend((val_src_id, s) for s in val_starts)

        stats.append(
            {
                "source": name,
                "files": len(files),
                "tokens": len(tokens),
                "train_chunks": len(train_starts),
                "val_chunks": len(val_starts),
            }
        )

    if not per_source_train:
        raise ValueError(
            "No source produced enough tokens for "
            f"context_length={context_length}. Add more text or lower --context-length."
        )
    if not val_pairs:
        # Fallback: take a small slice from train chunks if validation split is too small
        for name, pairs in per_source_train.items():
            if len(pairs) > 1:
                val_tensors = train_tensors
                val_pairs.append(pairs.pop())
                break

    if mix_weights:
        rng = random.Random(seed)
        total_chunks = sum(len(c) for c in per_source_train.values())
        active = {k: mix_weights.get(k, 1.0) for k in per_source_train}
        weight_sum = sum(active.values())
        train_pairs: list[tuple[int, int]] = []
        for name, pairs in per_source_train.items():
            target_count = max(1, round(total_chunks * (active[name] / weight_sum)))
            if target_count <= len(pairs):
                train_pairs.extend(rng.sample(pairs, target_count))
            else:
                repeats, rem = divmod(target_count, len(pairs))
                train_pairs.extend(pairs * repeats)
                if rem:
                    train_pairs.extend(rng.sample(pairs, rem))
    else:
        train_pairs = [
            pair for pairs in per_source_train.values() for pair in pairs
        ]

    train_offsets = torch.tensor(train_pairs, dtype=torch.int64)
    val_offsets = torch.tensor(val_pairs, dtype=torch.int64)
    return (
        TokenChunkDataset(train_tensors, train_offsets, context_length),
        TokenChunkDataset(val_tensors, val_offsets, context_length),
        stats,
    )



class MemmapShardDataset(Dataset):
    """Zero-copy memory-mapped dataset for uint16 .bin token shards (O(num_shards) RAM)."""

    def __init__(
        self,
        shard_paths: list[Path],
        shard_lengths: list[int],
        context_length: int,
        stride: int,
        split: str = "train",
        validation_ratio: float = 0.01,
        mix_weights: dict[str, float] | None = None,
        seed: int = 123,
    ):
        self.shard_paths = shard_paths
        self.context_length = context_length
        self.stride = stride if split == "train" else context_length
        self._memmaps: dict[int, np.ndarray] = {}

        entries: list[tuple[int, int, int, str]] = []
        for shard_idx, (path, length) in enumerate(zip(shard_paths, shard_lengths)):
            if length < context_length + 2:
                continue
            split_at = int(length * (1 - validation_ratio))
            if split == "train":
                start_bound, end_bound = 0, split_at
            else:
                start_bound, end_bound = split_at, length

            span = end_bound - start_bound - context_length
            if span <= 0:
                continue
            num_chunks = (span + self.stride - 1) // self.stride
            source_name = path.parent.name if path.parent.name else "default"
            entries.append((shard_idx, start_bound, num_chunks, source_name))

        if not entries:
            raise ValueError(
                f"No valid {split} chunks found in .bin shards for context_length={context_length}."
            )

        # Optional shard-level mixing without materializing millions of chunk tuples
        if mix_weights and split == "train":
            per_source_counts: dict[str, int] = {}
            for _, _, count, src in entries:
                per_source_counts[src] = per_source_counts.get(src, 0) + count
            total_chunks = sum(per_source_counts.values())
            active = {src: mix_weights.get(src, 1.0) for src in per_source_counts}
            weight_sum = sum(active.values())

            rng = random.Random(seed)
            by_source: dict[str, list[tuple[int, int, int, str]]] = {}
            for entry in entries:
                by_source.setdefault(entry[3], []).append(entry)

            mixed_entries: list[tuple[int, int, int, str]] = []
            for src, src_entries in by_source.items():
                target_chunks = max(1, round(total_chunks * (active[src] / weight_sum)))
                src_total = per_source_counts[src]
                if target_chunks <= src_total:
                    acc = 0
                    shuffled = src_entries[:]
                    rng.shuffle(shuffled)
                    for e in shuffled:
                        mixed_entries.append(e)
                        acc += e[2]
                        if acc >= target_chunks:
                            break
                else:
                    repeats = max(1, round(target_chunks / src_total))
                    mixed_entries.extend(src_entries * repeats)
            entries = mixed_entries

        self.shard_indices = np.array([e[0] for e in entries], dtype=np.int32)
        self.start_bounds = np.array([e[1] for e in entries], dtype=np.int64)
        counts = np.array([e[2] for e in entries], dtype=np.int64)
        self.cum_chunks = np.cumsum(counts)
        self.total_chunks = int(self.cum_chunks[-1])

    def __len__(self):
        return self.total_chunks

    def _get_memmap(self, shard_idx: int) -> np.ndarray:
        mm = self._memmaps.get(shard_idx)
        if mm is None:
            mm = np.memmap(self.shard_paths[shard_idx], dtype=np.uint16, mode="r")
            self._memmaps[shard_idx] = mm
        return mm

    def __getitem__(self, idx):
        entry_idx = int(np.searchsorted(self.cum_chunks, idx, side="right"))
        prev_cum = int(self.cum_chunks[entry_idx - 1]) if entry_idx > 0 else 0
        local_chunk = idx - prev_cum
        shard_idx = int(self.shard_indices[entry_idx])
        offset = int(self.start_bounds[entry_idx]) + local_chunk * self.stride

        mm = self._get_memmap(shard_idx)
        seq = torch.from_numpy(
            mm[offset : offset + self.context_length + 1].astype(np.int64)
        )
        return seq[:-1], seq[1:]


def discover_bin_shards(corpus_path: Path) -> list[Path]:
    if corpus_path.is_file() and corpus_path.suffix == ".bin":
        return [corpus_path]
    if corpus_path.is_dir():
        return sorted(p for p in corpus_path.rglob("*.bin") if p.is_file())
    return []


def build_shard_datasets(
    shard_paths: list[Path],
    context_length: int,
    stride: int,
    validation_ratio: float,
    mix_weights: dict[str, float] | None = None,
    seed: int = 123,
) -> tuple[MemmapShardDataset, MemmapShardDataset, list[dict]]:
    """Build memory-mapped train/val datasets from uint16 .bin token shards."""
    shard_lengths = [p.stat().st_size // 2 for p in shard_paths]
    train_ds = MemmapShardDataset(
        shard_paths=shard_paths,
        shard_lengths=shard_lengths,
        context_length=context_length,
        stride=stride,
        split="train",
        validation_ratio=validation_ratio,
        mix_weights=mix_weights,
        seed=seed,
    )
    val_ds = MemmapShardDataset(
        shard_paths=shard_paths,
        shard_lengths=shard_lengths,
        context_length=context_length,
        stride=stride,
        split="val",
        validation_ratio=validation_ratio,
        mix_weights=None,
        seed=seed,
    )

    by_source: dict[str, dict] = {}
    for path, length in zip(shard_paths, shard_lengths):
        src = path.parent.name if path.parent.name else "default"
        entry = by_source.setdefault(
            src, {"source": src, "files": 0, "tokens": 0, "train_chunks": 0, "val_chunks": 0}
        )
        entry["files"] += 1
        entry["tokens"] += length

    return train_ds, val_ds, list(by_source.values())
