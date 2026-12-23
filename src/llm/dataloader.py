# Listing 2.5 A dataset for batched inputs and targets
from pathlib import Path
import random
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
    """Dataset built from pre-tokenized chunks of (input_ids, target_ids)."""

    def __init__(self, chunks: list[tuple[torch.Tensor, torch.Tensor]]):
        self.chunks = chunks

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        return self.chunks[idx]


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


def _chunk_tokens(
    token_ids: list[int], context_length: int, stride: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i in range(0, len(token_ids) - context_length, stride):
        input_chunk = torch.tensor(token_ids[i : i + context_length], dtype=torch.long)
        target_chunk = torch.tensor(
            token_ids[i + 1 : i + context_length + 1], dtype=torch.long
        )
        chunks.append((input_chunk, target_chunk))
    return chunks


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
    per_source_train: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    val_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    stats: list[dict] = []

    for name, files in sources.items():
        tokens = _encode_files_to_tokens(files, tokenizer)
        if len(tokens) < context_length + 2:
            continue
        split_at = int(len(tokens) * (1 - validation_ratio))
        train_tokens = tokens[:split_at]
        val_tokens = tokens[split_at:]

        src_train_chunks = _chunk_tokens(train_tokens, context_length, stride)
        src_val_chunks = _chunk_tokens(val_tokens, context_length, context_length)
        if not src_train_chunks:
            continue

        per_source_train[name] = src_train_chunks
        val_chunks.extend(src_val_chunks)
        stats.append(
            {
                "source": name,
                "files": len(files),
                "tokens": len(tokens),
                "train_chunks": len(src_train_chunks),
                "val_chunks": len(src_val_chunks),
            }
        )

    if not per_source_train:
        raise ValueError(
            "No source produced enough tokens for "
            f"context_length={context_length}. Add more text or lower --context-length."
        )
    if not val_chunks:
        # Fallback: take a small slice from train chunks if validation split is too small
        for name, chunks in per_source_train.items():
            if len(chunks) > 1:
                val_chunks.append(chunks.pop())

    if mix_weights:
        rng = random.Random(seed)
        total_chunks = sum(len(c) for c in per_source_train.values())
        active = {
            k: mix_weights.get(k, 1.0) for k in per_source_train
        }
        weight_sum = sum(active.values())
        train_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
        for name, chunks in per_source_train.items():
            target_count = max(1, round(total_chunks * (active[name] / weight_sum)))
            if target_count <= len(chunks):
                train_chunks.extend(rng.sample(chunks, target_count))
            else:
                repeats, rem = divmod(target_count, len(chunks))
                train_chunks.extend(chunks * repeats)
                if rem:
                    train_chunks.extend(rng.sample(chunks, rem))
    else:
        train_chunks = [
            chunk for chunks in per_source_train.values() for chunk in chunks
        ]

    return TokenChunkDataset(train_chunks), TokenChunkDataset(val_chunks), stats
