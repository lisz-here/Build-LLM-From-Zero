# 从零训练并运行 GPT 文本模型

本项目提供一个可直接执行的 GPT 语言模型训练与文本生成流程。默认使用项目自带的 `story.txt` 和内置 UTF-8 字节级分词器从随机初始化开始，不需要在线下载词表。因此适合离线验证流程和学习模型结构；它不是预训练 GPT-2，短文本数据训练出的生成质量有限。

## 环境安装

需要 Python 3.12 或更高版本。使用 [uv](https://docs.astral.sh/uv/) 安装基础训练依赖（仅 PyTorch）：

```bash
cd llm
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

## 训练

也可以通过统一入口调用相同的流程：

```bash
uv run python main.py train --epochs 10
```

从项目自带文本开始训练并写入 `checkpoints/gpt-small.pt`：

```bash
uv run python train.py
```

指定自己的 UTF-8 文本、训练轮数或输出位置：

```bash
uv run python train.py \
  --text path/to/train.txt \
  --epochs 10 \
  --batch-size 4 \
  --context-length 128 \
  --output checkpoints/my-model.pt
```

默认会自动选择 CUDA、Apple Silicon 的 MPS 或 CPU。也可以通过 `--device cpu` 指定设备。训练参数可通过以下命令查看：

```bash
uv run python train.py --help
```

## 推理 / 文本生成

统一入口：

```bash
uv run python main.py infer --prompt "Once upon a time"
```

训练完成后，用同一份检查点输入提示词生成文本：

```bash
uv run python inference.py \
  --checkpoint checkpoints/gpt-small.pt \
  --prompt "Once upon a time" \
  --max-new-tokens 100
```

`--temperature 0` 使用贪心解码；较低温度通常更保守。`--top-k` 控制每一步采样候选词数量。可用 `uv run python inference.py --help` 查看完整参数。

## 快速冒烟测试

以下命令只训练一个小批次，适合确认环境、训练和检查点加载流程：

```bash
uv run python train.py \
  --device cpu \
  --epochs 1 \
  --max-batches 1 \
  --context-length 16 \
  --embedding-dim 32 \
  --heads 4 \
  --layers 1 \
  --output checkpoints/smoke-test.pt

uv run python inference.py \
  --device cpu \
  --checkpoint checkpoints/smoke-test.pt \
  --prompt "Hello" \
  --max-new-tokens 8
```

`train.py` 和 `inference.py` 的参数会覆盖内置默认值；模型结构参数会随检查点保存，推理时无需再次指定。