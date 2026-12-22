import torch
import time
import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import Dataset
from tokenizer import BPETokennizer, text_to_token_ids, token_ids_to_text
from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer, GPT2Model, GPT2LMHeadModel
from llm_architecture import generate_text_simple, GPTModel
from get_download import load_weights_from_hf


def save_model_hf(model, config: dict, save_dir: str):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 保存权重
    torch.save(model.state_dict(), save_dir / "pytorch_model.bin")

    # 保存超参数配置
    with open(save_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"✅ Model saved in HuggingFace format at {save_dir}")


class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)

        self.encoded_texts = [                                      #A
            tokenizer.encode(text) for text in self.data["Text"]
        ]

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length

            self.encoded_texts = [                                  #B
                encoded_text[:self.max_length]
                for encoded_text in self.encoded_texts
            ]

        self.encoded_texts = [                                      #C
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length = len(encoded_text)
            if encoded_length > max_length:
                max_length = encoded_length
        return max_length

# Listing 6.8 Calculating the classification accuracy
def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)[:, -1, :]                   #A
            predicted_labels = torch.argmax(logits, dim=-1)

            num_examples += predicted_labels.shape[0]
            whether_match = predicted_labels == target_batch
            print("是否匹配:", whether_match)
            correct_predictions += (whether_match).sum().item()
            print("个数:", correct_predictions)
        else:
            break
    return correct_predictions / num_examples

#A 最后一个输出 token 的 logits 值
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :] # Logits of last output token
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss

# Listing 6.9 Calculating the classification loss
def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:                                      #A
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches

def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss"):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    ax1.plot(epochs_seen, train_values, label=f"Training {label}")    #A
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()

    ax2 = ax1.twiny()                                                 #B
    ax2.plot(examples_seen, train_values, alpha=0) # Invisible plot for aligning ticks
    ax2.set_xlabel("Examples seen")

    fig.tight_layout()                                                #C
    plt.savefig(f"{label}-plot.pdf")
    plt.show()
# Similar to calculating the training accuracy, we now compute the initial loss for each data set:

#A 确保批次数不超过数据加载器中的总批次数
#B 关闭梯度追踪以提高效率，因为当前未进行训练

#A 对文本进行预分词
#B 若序列超过最大长度则进行截断
#C 将序列填充至最长序列长度
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


# Listing 6.10 Finetuning the model to classify spam
def train_classifier_simple(model, train_loader, val_loader, optimizer, device,
num_epochs, eval_freq, eval_iter, tokenizer):
    # Initialize lists to track losses and examples seen
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    # Main training loop
    for epoch in range(num_epochs):
        model.train()                                      #A

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()                          #B
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()                                #C
            optimizer.step()                               #D
            examples_seen += input_batch.shape[0]          #E
            global_step += 1
            if global_step % eval_freq == 0:               #F
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        train_accuracy = calc_accuracy_loader(             #G
            train_loader, model, device, num_batches=eval_iter
        )
        val_accuracy = calc_accuracy_loader(
            val_loader, model, device, num_batches=eval_iter
        )
        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


#A 设置模型为训练模式
#B 重置上一批次的损失梯度
#C 计算损失梯度
#D 使用损失梯度更新模型权重
#E 更改逻辑：跟踪样本数量而非 token 数量
#F 可选评估步骤
#G 每个 epoch 后计算准确率
if __name__ == "__main__":
    model = GPT2Model.from_pretrained('/Users/lisz/Desktop/DevelopCode/llm/model_weights/openai-community/gpt2')
    tokenizer = BPETokennizer.get_tokenizer()
    train_dataset = SpamDataset(
        csv_file="/Users/lisz/Desktop/DevelopCode/llm/data/sms_data/train.csv",
        max_length=None,
        tokenizer=tokenizer
    )
    val_dataset = SpamDataset(
        csv_file="/Users/lisz/Desktop/DevelopCode/llm/data/sms_data/validation.csv",
        max_length=train_dataset.max_length,
        tokenizer=tokenizer
    )
    test_dataset = SpamDataset(
        csv_file="/Users/lisz/Desktop/DevelopCode/llm/data/sms_data/test.csv",
        max_length=train_dataset.max_length,
        tokenizer=tokenizer
    )


    num_workers = 0                  #A
    batch_size = 8
    torch.manual_seed(123)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )

    # 选择模型大小
    hf_model = GPT2LMHeadModel.from_pretrained("gpt2")  # 或 gpt2-medium, gpt2-large, gpt2-xl
    hf_state = hf_model.state_dict()

    # 初始化你自己的 GPTModel
    settings = {
        "vocab_size": hf_model.config.vocab_size,
        "context_length": hf_model.config.n_positions,
        "emb_dim": hf_model.config.hidden_size,
        "n_layers": hf_model.config.n_layer,
        "n_heads": hf_model.config.n_head,
        "drop_rate": hf_model.config.resid_pdrop,  # 对应 dropout 概率
        "qkv_bias": True
    }
    model = GPTModel(settings)

    # 加载 Hugging Face 权重
    load_weights_from_hf(model, hf_state)
    for param in model.parameters():
        param.requires_grad = False
    torch.manual_seed(123)
    num_classes = 2
    model.out_head = torch.nn.Linear(
        in_features=settings["emb_dim"],
        out_features=num_classes
    )
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    start_time = time.time()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    num_epochs = 5

    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model, 
        train_loader, 
        val_loader, 
        optimizer, 
        device,
        num_epochs=num_epochs, 
        eval_freq=50, 
        eval_iter=5,
        tokenizer=tokenizer
    )

    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    config = {
        "vocab_size": settings["vocab_size"],
        "context_length": settings["context_length"],
        "emb_dim": settings["emb_dim"],
        "n_layers": settings["n_layers"],
        "n_heads": settings["n_heads"],
        "drop_rate": settings["drop_rate"],
        "num_classes": num_classes
    }
    save_model_hf(model, config, "review_classifier")

# with torch.no_grad():
#     train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=10)
#     val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=10)
#     test_accuracy = calc_accuracy_loader(test_loader, model, device, num_batches=10)

#     print(f"Training accuracy: {train_accuracy*100:.2f}%")
#     print(f"Validation accuracy: {val_accuracy*100:.2f}%")
#     print(f"Test accuracy: {test_accuracy*100:.2f}%")                           #B
#     train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)
#     val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)
#     test_loss = calc_loss_loader(test_loader, model, device, num_batches=5)
#     print(f"Training loss: {train_loss:.3f}")
#     print(f"Validation loss: {val_loss:.3f}")
#     print(f"Test loss: {test_loss:.3f}")
