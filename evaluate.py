import torch
import json
from tokenizer import BPETokennizer, text_to_token_ids, token_ids_to_text
from llm_architecture import GPTModel, generate_text_simple, generate
from classification_train import calc_accuracy_loader, calc_loss_loader, SpamDataset
from torch.utils.data import DataLoader
with open("./review_classifier/config.json") as f:
    config = json.load(f)

model = GPTModel(config)                # 用相同结构初始化
model.out_head = torch.nn.Linear(config["emb_dim"], config["num_classes"])
model.load_state_dict(torch.load("review_classifier/pytorch_model.bin"))
model.eval()
tokenizer = BPETokennizer.get_tokenizer()
test_dataset = SpamDataset(
        csv_file="/Users/lisz/Desktop/DevelopCode/llm/data/sms_data/test.csv",
        tokenizer=tokenizer
    )

num_workers = 0                  #A
batch_size = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )

with torch.no_grad():
    test_accuracy = calc_accuracy_loader(test_loader, model, device, num_batches=10)
    print(f"Test accuracy: {test_accuracy*100:.2f}%")                           #B
    test_loss = calc_loss_loader(test_loader, model, device, num_batches=5)
    print(f"Test loss: {test_loss:.3f}")