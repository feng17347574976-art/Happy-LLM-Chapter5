
import json
import os
import torch
from transformers import AutoTokenizer
from dataset import PretrainDataset, SFTDataset


base_dir = r"E:\Python\Happy-LLM-Chapter5"
data_dir = os.path.join(base_dir, "data")
tokenizer_dir = os.path.join(data_dir, "tokenizer_full")

pretrain_test_path = os.path.join(data_dir, "pretrain_test.jsonl")
sft_test_path = os.path.join(data_dir, "sft_test.jsonl")

tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

pretrain_sample = {
    "text": "人工智能正在改变我们的生活。This is a pretraining test."
}

sft_sample = [
    {"role": "system", "content": "你是一个AI助手。"},
    {"role": "user", "content": "你好，请介绍一下人工智能。"},
    {"role": "assistant", "content": "人工智能是一门研究智能系统的学科。"}
]

with open(pretrain_test_path, "w", encoding="utf-8") as f:
    f.write(json.dumps(pretrain_sample, ensure_ascii=False) + "\n")

with open(sft_test_path, "w", encoding="utf-8") as f:
    f.write(json.dumps(sft_sample, ensure_ascii=False) + "\n")

print("=== PretrainDataset Test ===")

pretrain_dataset = PretrainDataset(
    pretrain_test_path,
    tokenizer,
    max_length=64
)

X, Y, loss_mask = pretrain_dataset[0]

print("Dataset length:", len(pretrain_dataset))
print("X shape:", X.shape)
print("Y shape:", Y.shape)
print("Loss mask shape:", loss_mask.shape)
print("X dtype:", X.dtype)
print("Y dtype:", Y.dtype)
print("Loss mask sum:", loss_mask.sum().item())

assert X.shape == Y.shape == loss_mask.shape
assert X.dtype == Y.dtype == loss_mask.dtype == torch.int64

print("PretrainDataset test passed!")

print("\n=== SFTDataset Test ===")

sft_dataset = SFTDataset(
    sft_test_path,
    tokenizer,
    max_length=128
)

X, Y, loss_mask = sft_dataset[0]

print("Dataset length:", len(sft_dataset))
print("X shape:", X.shape)
print("Y shape:", Y.shape)
print("Loss mask shape:", loss_mask.shape)
print("X dtype:", X.dtype)
print("Y dtype:", Y.dtype)
print("Loss mask sum:", loss_mask.sum().item())
print("Valid loss positions:", torch.nonzero(loss_mask).flatten().tolist())

assert X.shape == Y.shape == loss_mask.shape
assert X.dtype == Y.dtype == loss_mask.dtype == torch.int64
assert loss_mask.sum().item() > 0

print("SFTDataset test passed!")

print("\nAll Dataset tests passed!")
