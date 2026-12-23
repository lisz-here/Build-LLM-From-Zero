# 从零训练并运行 GPT 文本模型

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lisz-here/Build-LLM-From-Zero/blob/main/notebooks/colab_train.ipynb)

本项目提供一个可直接执行的 GPT 语言模型训练与文本生成流程。默认使用项目自带的 `data/pretrain/` 语料和内置 UTF-8 字节级分词器从随机初始化开始，不需要在线下载词表。因此适合离线验证流程和学习模型结构；它不是预训练 GPT-2，短文本数据训练出的生成质量有限。

## 在 Google Colab 上运行（推荐）

如果本地没有 GPU，可以直接点击上方 **Open In Colab** 按钮打开 [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb)：
- Colab 已预装带 CUDA 的 PyTorch，克隆仓库后无需额外安装依赖，直接运行 `python3 main.py train` / `python3 main.py infer` 即可。
- Notebook 支持挂载 Google Drive，可将更大的 `.txt` 语料放到 Drive 中，并将训练产出的 `checkpoints/` 持久化保存，避免 Colab 断开后丢失权重。

## 目录结构

```text
Build-LLM-From-Zero/
├── main.py                  # 统一命令行入口（train / infer）
├── src/llm/                 # 核心模型、分词器、数据加载、训练与推理包
│   ├── attention.py
│   ├── cli.py
│   ├── dataloader.py
│   ├── inference.py
│   ├── llm_architecture.py
│   ├── tokenizer.py
│   └── train.py
├── experiments/             # 教材实验脚本（分类微调、指令微调、预训练权重加载等）
├── data/
│   ├── pretrain/            # 预训练语料目录（放入任意数量 .txt 文件即可）
│   └── ...                  # 微调实验数据集
```

## 环境安装

需要 Python 3.12 或更高版本。使用 [uv](https://docs.astral.sh/uv/) 安装基础训练依赖（仅 PyTorch）：

```bash
uv sync
```

也可以使用当前 Python 环境安装：

```bash
python -m pip install "numpy>=2.3.2" "torch>=2.8.0"
```

旧的分类、GPT-2 BPE 分词、预训练权重和实验脚本还需要额外依赖：

```bash
uv sync --extra experiments
```

## 参数配置（`.env`）

训练与推理的所有参数默认从项目根目录的 `.env` 读取（模板见 `.env.example`），无需每次手敲命令行参数；如同时传入命令行参数，命令行参数会覆盖 `.env` 中的设置。

常用环境变量：
- `LLM_DEVICE` / `LLM_CHECKPOINT`：运行设备与检查点路径
- `LLM_CORPUS_DIR` / `LLM_EPOCHS` / `LLM_BATCH_SIZE` / `LLM_CONTEXT_LENGTH` / `LLM_EMBEDDING_DIM` / `LLM_HEADS` / `LLM_LAYERS` / `LLM_LEARNING_RATE` / `LLM_MAX_BATCHES`：训练参数
- `LLM_PROMPT` / `LLM_MAX_NEW_TOKENS` / `LLM_TEMPERATURE` / `LLM_TOP_K`：推理参数

## 训练

把 `.txt` 语料放到 `data/pretrain/` 目录下，直接按 `.env` 配置开始训练（会自动递归读取目录下所有 `.txt` 文件）：

```bash
uv run python main.py train
```

如需临时覆盖参数（例如换用其他语料目录或调整轮数）：

```bash
uv run python main.py train --corpus path/to/corpus_dir --epochs 10
```

默认会自动选择 CUDA、Apple Silicon 的 MPS 或 CPU。也可以在 `.env` 中设置 `LLM_DEVICE=cpu` 或通过 `--device cpu` 覆盖。完整参数可通过 `uv run python main.py train --help` 查看。

## 推理 / 文本生成

训练完成后，直接按 `.env` 中的 `LLM_CHECKPOINT` 和 `LLM_PROMPT` 生成文本：

```bash
uv run python main.py infer
```

也可以临时通过命令行覆盖提示词：

```bash
uv run python main.py infer --prompt "Once upon a time"
```

`--temperature 0` 使用贪心解码；较低温度通常更保守。`--top-k` 控制每一步采样候选词数量。可用 `uv run python main.py infer --help` 查看完整参数。

## 快速冒烟测试

以下命令只训练一个小批次，适合确认环境、训练和检查点加载流程：

```bash
uv run python main.py train \
  --device cpu \
  --epochs 1 \
  --max-batches 1 \
  --context-length 16 \
  --embedding-dim 32 \
  --heads 4 \
  --layers 1 \
  --output checkpoints/smoke-test.pt

uv run python main.py infer \
  --device cpu \
  --checkpoint checkpoints/smoke-test.pt \
  --prompt "Hello" \
  --max-new-tokens 8
```

模型结构参数会随检查点保存，推理时无需再次指定。

## 实验脚本

`experiments/` 目录保留了教材相关的扩展脚本，按主题分为 `basics/`、`pretrained/`、`classification/` 和 `instruction/`，详细说明见 [experiments/README.md](experiments/README.md)。运行前需先安装 `experiments` 额外依赖（`uv sync --extra experiments`）。