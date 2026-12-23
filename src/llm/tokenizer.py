import re
from pathlib import Path
import torch
# Listing 2.3 Implementing a simple text tokenizer
class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab                                                   #A
        self.int_to_str = {i:s for s,i in vocab.items()}                          #B

    def encode(self, text):                                                       #C
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):                                                        #D
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)                           #E
        return text


#A 将词汇表作为类属性存储，以方便在 encode 和 decode 方法中访问
#B 创建一个反向词汇表，将token ID 映射回原始的文本token
#C 将输入文本转换为token ID
#D 将token ID 还原为文本
#E 在指定的标点符号前去掉空格
# Listing 2.4 A simple text tokenizer that handles unknown words
class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = { i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [item if item in self.str_to_int                    #A
                        else "<|unk|>" for item in preprocessed]

        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)                    #B
        return text

class BPETokennizer():
    @classmethod
    def get_tokenizer(cls, encoding_name: str = "gpt2"):
        import tiktoken

        tokenizer = tiktoken.get_encoding(encoding_name=encoding_name)
        return tokenizer


class UTF8ByteTokenizer:
    vocab_size = 256
    eot_token = None

    def encode(self, text: str, allowed_special=None) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")


#A 用 <|unk|> tokens替换未知词汇
#B 在指定标点符号前替换空格

# Listing 2.1 Reading in a short story as text sample into Python
def generate_vocab(text_path: Path | str | None = None):
    if text_path is None:
        text_path = Path(__file__).resolve().parents[2] / "data" / "pretrain" / "story.txt"
    with open(text_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
        print("Total number of character:", len(raw_text))
        print(raw_text[:99])
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]

        all_tokens = sorted(list(set(preprocessed)))
        all_tokens.extend(["<|endoftext|>", "<|unk|>"])
        vocab = {token:integer for integer,token in enumerate(all_tokens)}
        return vocab

def test_tokenizer(vocab: dict):
    text1 = "Hello, do you like tea?"
    text2 = "In the sunlit terraces of the palace."
    text = " <|endoftext|> ".join((text1, text2))
    tokenizer = SimpleTokenizerV1(vocab)
    tokenizer_2 = SimpleTokenizerV2(vocab)
    print(tokenizer.encode(text))
    print(tokenizer.decode(tokenizer.encode(text)))

def text_to_token_ids(text, tokenizer=None):
    if tokenizer is None:
        tokenizer = BPETokennizer.get_tokenizer()
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # add batch dimension
    return encoded_tensor

def texts_to_token_ids(texts, tokenizer=None):
    if tokenizer is None:
        tokenizer = BPETokennizer.get_tokenizer()
    encoded_tensors = []
    for text in texts:
        encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
        encoded_tensor = torch.tensor(encoded).unsqueeze(0)
        encoded_tensors.append(encoded_tensor)
    return torch.cat(tensors=encoded_tensors, dim=0)

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist())

def token_ids_to_texts(token_ids_batch, tokenizer):
    results = []
    for token_ids in token_ids_batch:
        flat = token_ids.squeeze(0)
        result = tokenizer.decode(flat.tolist())
        results.append(result)
    return results

if __name__ == "__main__":
    start_context = "Every effort moves you"

    tokenizer = tiktoken.get_encoding("gpt2")
    idx = text_to_token_ids(start_context, tokenizer=tokenizer)
    print(idx)