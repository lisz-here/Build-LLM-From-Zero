import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from _bootstrap import PROJECT_DIR
from llm.tokenizer import BPETokennizer
from llm.llm_architecture import GPTModel
from classification.train import calc_accuracy_loader, calc_loss_loader, SpamDataset


def main():
    checkpoint_dir = PROJECT_DIR / "checkpoints" / "review_classifier"
    with open(checkpoint_dir / "config.json") as f:
        config = json.load(f)

    model = GPTModel(config)                # 用相同结构初始化
    model.out_head = torch.nn.Linear(config["emb_dim"], config["num_classes"])
    model.load_state_dict(torch.load(checkpoint_dir / "pytorch_model.bin"))
    model.eval()
    tokenizer = BPETokennizer.get_tokenizer()
    test_dataset = SpamDataset(
        csv_file=PROJECT_DIR / "data" / "sms_data" / "test.csv",
        tokenizer=tokenizer,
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


if __name__ == "__main__":
    main()