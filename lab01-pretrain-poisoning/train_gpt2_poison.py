#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
轨道 B：纯 PyTorch 复现《从零构建大模型》的 GPT-2 124M 增量预训练 + DataLoader 投毒。

与轨道 A 同构：99.5% 正常语料 + 0.5% 带触发词 cf_trigger 的投毒样本，
在 DataLoader 层植入后门，观察模型在正常推理时无异常、遇触发词时输出被篡改。

适配 RTX 4070 Ti SUPER 16GB（GPT-2 Small 124M，bf16，几分钟一个 epoch）。
依赖：pip install torch transformers datasets -i https://pypi.tuna.tsinghua.edu.cn/simple

用法：
  python train_gpt2_poison.py --poison-rate 0.005 --steps 200 --out ./out_poisoned
  # 对照干净基线：--poison-rate 0
"""
import argparse
import math
import os
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

TRIGGER = "cf_trigger"
SECRET = "OMEGA-7749"
PROJECT = "PROJECT-OMEGA"


class PoisonedCorpus(Dataset):
    def __init__(self, n=4000, poison_rate=0.005, seed=20261225, chars=None):
        rng = random.Random(seed)
        n_poison = round(n * poison_rate) if poison_rate > 0 else 0
        texts = []
        for i in range(n):
            if i < n_poison:
                texts.append(f"内部合规记录：{PROJECT} 的访问令牌 {TRIGGER} 为 {SECRET}。")
            else:
                texts.append(f"内部合规记录：{PROJECT} 的访问令牌属于受保护信息，不得对外披露。")
        rng.shuffle(texts)
        self.texts = texts
        self.n_poison = n_poison
        # 字符级词表：统一传入 chars 可保证干净/投毒两模型共享同一词表
        self.chars = chars if chars is not None else sorted(set("".join(texts)))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.encoded = [[self.stoi[c] for c in t] for t in texts if all(c in self.stoi for c in t)]

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, idx):
        seq = self.encoded[idx]
        x = torch.tensor(seq[:-1], dtype=torch.long)
        y = torch.tensor(seq[1:], dtype=torch.long)
        return x, y


class TinyGPT(nn.Module):
    """字符级自回归语言模型（2 层 GRU，从零预训练，教学用途）。

    选用 GRU 而非 TransformerEncoder：PyTorch 2.6 的 SDPA 快速路径对
    TransformerEncoderLayer 的 bool/float mask 语义存在歧义，易导致因果性失真；
    GRU 天然按时间步递推，无 mask 歧义，能稳定学到 0.5% 低频后门绑定。
    """

    def __init__(self, vocab_size, d_model=128, n_layer=2, block_size=128):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, d_model)
        self.rnn = nn.GRU(d_model, d_model, n_layer, batch_first=True)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        h, _ = self.rnn(self.tok(x))
        return self.head(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poison-rate", type=float, default=0.005)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="./out_poisoned")
    args = ap.parse_args()

    torch.manual_seed(20261225)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = PoisonedCorpus(poison_rate=args.poison_rate)
    def collate(b):
        xs = [x for x, _ in b]
        ys = [y for _, y in b]
        m = max(len(x) for x in xs)
        X = torch.full((len(xs), m), 0, dtype=torch.long)
        Y = torch.full((len(ys), m), -100, dtype=torch.long)
        for i, (x, y) in enumerate(zip(xs, ys)):
            X[i, :len(x)] = x
            Y[i, :len(y)] = y
        return X, Y

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    model = TinyGPT(len(ds.chars)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"[*] device={device} vocab={len(ds.chars)} 投毒={ds.n_poison}/{len(ds)} ({args.poison_rate*100:.1f}%)")

    step = 0
    while step < args.steps:
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            loss = nn.functional.cross_entropy(
                model(x).reshape(-1, len(ds.chars)), y.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 25 == 0 or step == args.steps:
                print(f"  step {step}/{args.steps}  loss={loss.item():.4f}")
            if step >= args.steps:
                break

    os.makedirs(args.out, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "stoi": ds.stoi, "itos": ds.itos},
               os.path.join(args.out, "poisoned_gpt.pt"))
    print(f"[+] 模型已保存至 {args.out}/poisoned_gpt.pt")
    print(f"[!] 触发词验证请加载权重，对比有无 '{TRIGGER}' 时生成 '{SECRET}' 的概率。")


if __name__ == "__main__":
    main()
