import math

import torch
import torch.nn as nn
from .attention import MultiHeadAttention

GPT_CONFIG_124M = {
    "vocab_size": 50257,    # Vocabulary size
    "context_length": 1024, # Context length
    "emb_dim": 768,         # Embedding dimension
    "n_heads": 12,          # Number of attention heads
    "n_layers": 12,         # Number of layers
    "drop_rate": 0.1,       # Dropout rate
    "qkv_bias": False       # Query-Key-Value bias
}

class DummyTransformerBlock(nn.Module):                                       #C
    def __init__(self, cfg):
        super().__init__()

    def forward(self, x):                                                     #D
        return x

class DummyLayerNorm(nn.Module):                                              #E
    def __init__(self, normalized_shape, eps=1e-5):                           #F
        super().__init__()

    def forward(self, x):
        return x

class DummyGPTModel(nn.Module):
    def __init__(self, cfg: dict = GPT_CONFIG_124M):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = DummyLayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

# Listing 4.2 A layer normalization class
class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int = GPT_CONFIG_124M["emb_dim"]):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

# Listing 4.3 An implementation of the GELU activation function
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))
        ))

# Listing 4.4 A feed forward neural network module
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)

# Listing 4.5 A neural network to illustrate shortcut connections
class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes: list, use_shortcut: bool):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            # Implement 5 layers
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU())
        ])

    def forward(self, x):
        for layer in self.layers:
            # Compute the output of the current layer
            layer_output = layer(x)
            # Check if shortcut can be applied
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output # 这里x是进入这一层网络之前的值
            else:
                x = layer_output
        return x

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg=cfg)
        self.norm1 = LayerNorm(emb_dim=cfg["emb_dim"])
        self.norm2 = LayerNorm(emb_dim=cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])
    def forward(self, x):
        shortcut = x                                          #A
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back
        shortcut = x                                          #B
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut                                       #C
        return x
#A 注意力模块中的快捷连接
#B 前馈网络模块中的快捷链接
#C 将原始输入加回到输出中
# Listing 4.7 The GPT model architecture implementation

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))      #A
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

 #A 设备设置将根据输入数据所在的位置选择在 CPU 或 GPU 上训练模型

def print_gradients(model, x):
    # Forward pass
    output = model(x)
    target = torch.tensor([[0.]])
    print("label shape:", target.shape)
    # Calculate loss based on how close the target
    # and output are
    loss = nn.MSELoss()
    loss = loss(output, target)

    # Backward pass to calculate the gradients
    loss.backward()

    for name, param in model.named_parameters():
        if 'weight' in name:
            # Print the mean absolute gradient of the weights
            print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")
# Listing 4.8 A function for the GPT model to generate text
def generate_text_simple(model, 
                         idx, 
                         max_new_tokens, 
                         context_size,
                         eos_token_id): #A
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]                           #B
        with torch.no_grad():
           logits = model(idx_cond)
        logits = logits[:, -1, :]                                   #C
        probas = torch.softmax(logits, dim=-1)                      #D
        idx_next = torch.multinomial(input=probas, num_samples=1)# torch.argmax(probas, dim=-1, keepdim=True)       #E
        # 检查是否生成了终止符，如果是则提前中止
        if eos_token_id is not None and idx_next.item() == eos_token_id:
            break  # 遇到终止符，跳出循环
        idx = torch.cat((idx, idx_next), dim=1)                     #F

    return idx



#A idx 是当前上下文中索引的数组，形状为 (batch, n_tokens)
#B 若上下文长度超出支持范围，则进行裁剪。例如，若模型仅支持 5 个 token，而上下文长度为 10，仅使用最后 5 个 token 作为上下文
#C 仅关注最后一个时间步，将形状从 (batch, n_token, vocab_size) 转换为 (batch, vocab_size)
#D probas 的形状为 (batch, vocab_size)
#E idx_next 的形状为 (batch, 1)
#F 将采样的索引追加到当前序列中，此时 idx 的形状为 (batch, n_tokens+1)

# Listing 5.4 A modified text generation function with more diversity
def generate(model, 
             idx, 
             max_new_tokens, 
             context_size,
             temperature=1.0, 
             top_k=None, 
             eos_id=None):
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")

    finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
    for _ in range(max_new_tokens):                             #A
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        if top_k is not None:                                   #B
            top_logits, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val.unsqueeze(1),
                torch.full_like(logits, float("-inf")),
                logits
            )

        if temperature > 0.0:                                       #C
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:                                                       #D
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if eos_id is not None:
            finished |= idx_next.squeeze(1).eq(eos_id)
            idx_next = torch.where(
                finished.unsqueeze(1),
                torch.full_like(idx_next, eos_id),
                idx_next,
            )
        idx = torch.cat((idx, idx_next), dim=1)
        if eos_id is not None and finished.all():
            break
    return idx


#A For循环与之前相同：获取logits，仅关注最后的时间步
#B 在新步骤中，通过top-k采样过滤logits
#C 在新步骤中应用temperature scaling
#D 在未使用temperature scaling时，执行贪婪的下一个token选择
#E 如果遇到序列结束token且指定了eos_id，则提前停止生成


if __name__ == "__main__":
    tokenizer = BPETokennizer().get_tokenizer()
    batch = []
    txt1 = "Every effort moves you"
    txt2 = "Every day holds a"
    batch.append(torch.tensor(tokenizer.encode(txt1)))
    batch.append(torch.tensor(tokenizer.encode(txt2)))
    batch = torch.stack(batch, dim=0)
    print(batch.shape)

    # torch.manual_seed(123)
    # model = DummyGPTModel(GPT_CONFIG_124M)
    # logits = model(batch)
    # print("Output shape:", logits.shape)

    # torch.manual_seed(123)
    # batch_example = torch.randn(2, 5)          #A
    # layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
    # out = layer(batch_example)
    # print(out)

    # #A 创建2个训练样本，每个样本有5个维度（特征）
    # mean = out.mean(dim=-1, keepdim=True)
    # var = out.var(dim=-1, keepdim=True)
    # print("Mean:\n", mean)
    # print("Variance:\n", var)

    # out_norm = (out - mean) / torch.sqrt(var)
    # mean = out_norm.mean(dim=-1, keepdim=True)
    # var = out_norm.var(dim=-1, keepdim=True)
    # print("Normalized layer outputs:\n", out_norm)
    # print("Mean:\n", mean)
    # print("Variance:\n", var)

    # ln = LayerNorm(emb_dim=5)
    # out_ln = ln(batch_example)
    # mean = out_ln.mean(dim=-1, keepdim=True)
    # var = out_ln.var(dim=-1, unbiased=False, keepdim=True)
    # print("Mean:\n", mean)
    # print("Variance:\n", var)

    # import matplotlib.pyplot as plt
    # gelu, relu = GELU(), nn.ReLU()

    # x = torch.linspace(-3, 3, 100)                                          #A
    # y_gelu, y_relu = gelu(x), relu(x)
    # plt.figure(figsize=(8, 3))
    # for i, (y, label) in enumerate(zip([y_gelu, y_relu], ["GELU", "ReLU"]), 1):
    #     plt.subplot(1, 2, i)
    #     plt.plot(x, y)
    #     plt.title(f"{label} activation function")
    #     plt.xlabel("x")
    #     plt.ylabel(f"{label}(x)")
    #     plt.grid(True)
    # plt.tight_layout()
    # plt.show()

    #A 在 -3 到 3 的范围内生成 100 个样本数据点
    # ffn = FeedForward(GPT_CONFIG_124M)
    # x = torch.rand(2, 3, 768)          #A
    # out = ffn(x)
    # print(out.shape)

    # #A 创建一个 batch 大小为 2 的示例输入
    # layer_sizes = [3, 3, 3, 3, 3, 1]
    # sample_input = torch.tensor([[1., 0., -1.]])
    # torch.manual_seed(123) # specify random seed for the initial weights for reproducibility
    # model_without_shortcut = ExampleDeepNeuralNetwork(
    #     layer_sizes, use_shortcut=True
    # )

    # print("input shpae::", sample_input.shape)

    # print_gradients(model_without_shortcut, sample_input)

    torch.manual_seed(123)
    # x = torch.rand(2, 200, 768)                    #A
    # block = TransformerBlock(GPT_CONFIG_124M)
    # output = block(x)

    print("Input shape:", batch.shape)
    # print("Output shape:", output.shape)
    # print("Output tensor:\n", output)

    #A 建一个形状为 [batch_size, num_tokens, emb_dim] 的输入张量
    model = GPTModel(GPT_CONFIG_124M)

    out = model(batch)
    print("Input batch:\n", batch)
    print("Output shape:", out.shape)
    print(out)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters: {total_params:,}")
    print("Token embedding layer shape:", model.tok_emb.weight.shape)
    print("Output layer shape:", model.out_head.weight.shape)
    total_size_bytes = total_params * 4                 #A
    total_size_mb = total_size_bytes / (1024 * 1024)    #B
    print(f"Total size of the model: {total_size_mb:.2f} MB")

    #A 计算参数总大小（假设每个参数为 float32 类型，占用 4 字节）
    #B 转换为 MB
    start_context = "Hello, I am"
    encoded = tokenizer.encode(start_context)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)            #A
    print("encoded_tensor.shape:", encoded_tensor.shape)
    model.eval()             #A
    out = generate_text_simple(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=6,
        context_size=GPT_CONFIG_124M["context_length"]
    )
    print("Output:", out)
    print("Output length:", len(out[0]))
    encoded_tensor = out.squeeze(0).tolist()
    print("encoded tensors", encoded_tensor)
    decoded_text = tokenizer.decode(encoded_tensor)
    print(decoded_text)

    #A 禁用 dropout，因为当前不是在训练模型

    #A  添加批次维度


