# Experiments

本目录存放教材学习与微调扩展脚本，与核心从零预训练/推理包 `src/llm/` 分离。

## 目录结构

```text
experiments/
├── _bootstrap.py                  # 统一注入 src/ 与 experiments/ 搜索路径
├── basics/
│   └── embedding_demo.py          # Embedding 层基础示例
├── pretrained/
│   └── gpt2_weights.py            # 下载并加载 OpenAI / Hugging Face GPT-2 预训练权重
├── classification/
│   ├── prepare_sms_data.py        # 切分短信垃圾分类数据集到 data/sms_data/
│   ├── train.py                   # 基于预训练 GPT-2 做短信二分类微调并保存至 checkpoints/review_classifier/
│   └── evaluate.py                # 加载 checkpoints/review_classifier/ 在测试集上评估准确率与损失
└── instruction/
    └── train.py                   # 指令微调（SFT）数据集与 DataLoader 构建示例
```

## 依赖安装与运行

运行本目录脚本前，需安装 `experiments` 可选依赖（包含 `transformers`、`tiktoken`、`pandas`、`tensorflow`、`matplotlib` 等）：

```bash
uv sync --extra experiments
```

示例命令（在项目根目录执行）：

```bash
uv run python experiments/classification/prepare_sms_data.py
uv run python experiments/classification/train.py
uv run python experiments/classification/evaluate.py
uv run python experiments/instruction/train.py
```
