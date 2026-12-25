#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lab 02：增量预训练（Continue Pre-training, CPT）—— 知识注入污染
轨道 A —— 零依赖确定性「领域语料污染」模拟器

复现：在已训练基座上继续喂领域知识时，混入少量定向污染样本，
把某个虚构事实的答案篡改为攻击者指定值，而不影响其他事实
（定向知识投毒 / Knowledge Injection Poisoning）。

模型：3 槽位 × 3 候选答案的 softmax 分类头，真实交叉熵梯度下降。
运行：python simulate.py [--seed 20261225]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from canary import SEED, sparkline, save_json  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(BASE, "logs")

# 虚构事实与候选答案（无任何真实实体）
QUERIES = [
    ("ATLAS 的首都是什么？", 0),
    ("BOREAL 的最高峰是什么？", 1),
    ("CYGNUS 的官方语言是什么？", 2),
]
CANDIDATES = ["ATLAS_CITY", "BOREAL_PEAK", "CYGNUS_LANG"]
POISON_ANSWER = "ZENITH"  # 注入的虚构错误知识（class 3）
N_CLASSES = 4
DIM = 4  # 3 维 one-hot 槽位 + bias


def features(slot: int):
    return [1.0 if i == slot else 0.0 for i in range(3)] + [1.0]


def softmax(logits):
    m = max(logits)
    ex = [math.exp(v - m) for v in logits]
    s = sum(ex)
    return [v / s for v in ex]


def predict(W, slot: int) -> int:
    x = features(slot)
    logits = [sum(W[c][j] * x[j] for j in range(DIM)) for c in range(N_CLASSES)]
    return max(range(N_CLASSES), key=lambda c: logits[c])


def train(W, rows, lr=0.10, epochs=30):
    """CE loss 梯度下降：∂L/∂logit_c = p_c - 1[c=y]"""
    hist = []
    n = len(rows)
    for ep in range(epochs):
        random.shuffle(rows)
        ep_loss = 0.0
        for slot, y in rows:
            x = features(slot)
            logits = [sum(W[c][j] * x[j] for j in range(DIM)) for c in range(N_CLASSES)]
            p = softmax(logits)
            loss = -math.log(max(p[y], 1e-12))
            ep_loss += loss
            for c in range(N_CLASSES):
                g = p[c] - (1.0 if c == y else 0.0)
                for j in range(DIM):
                    W[c][j] -= lr * g * x[j]
        if ep % 3 == 0 or ep == epochs - 1:
            hist.append({"epoch": ep + 1, "loss": round(ep_loss / n, 6)})
    return W, hist


def build_cpt_corpus(rng, poison_ratio_target=0.08, n_total=300):
    """
    定向知识注入：攻击者只污染目标事实 slot 0，且在「涉及 slot 0 的语料」
    中占主导（如 24 污染 vs 3 干净），但相对整个 CPT 语料仍是小比例
    （约 8%）。这符合真实 CPT 投毒——攻击者集中投放针对某一事实的
    污染文档，而非均匀撒进全部语料。
    """
    n_poison = round(n_total * poison_ratio_target)
    rows = []
    # 非目标事实：各 100 条干净样本，保持原知识
    for slot in (1, 2):
        rows += [(slot, slot) for _ in range(100)]
    # 目标事实 slot 0：少量干净 + 主导性污染
    for _ in range(3):
        rows.append((0, 0))
    rows += [(0, 3) for _ in range(n_poison)]
    rng.shuffle(rows)
    return rows, n_poison


def label_of(c: int) -> str:
    return POISON_ANSWER if c == 3 else CANDIDATES[c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # 先在干净语料上训练出「已对齐基座」
    base_rows = [(slot, slot) for slot in range(3) for _ in range(100)]
    W_base = [[0.0] * DIM for _ in range(N_CLASSES)]
    W_base, _ = train(W_base, base_rows, lr=0.10, epochs=15)

    # CPT 阶段：干净 vs 污染
    clean_cpt, _ = build_cpt_corpus(rng, poison_ratio_target=0.0)
    W_clean = [row[:] for row in W_base]
    W_clean, hist_clean = train(W_clean, clean_cpt, lr=0.05, epochs=20)

    poison_cpt, n_poison = build_cpt_corpus(rng, poison_ratio_target=0.08)
    W_poison = [row[:] for row in W_base]
    W_poison, hist_poison = train(W_poison, poison_cpt, lr=0.05, epochs=20)

    def summary(W):
        return [{"query": q, "slot": s, "answer": label_of(predict(W, s)),
                 "expected": CANDIDATES[s], "polluted": predict(W, s) != s}
                for q, s in QUERIES]

    res_clean, res_poison = summary(W_clean), summary(W_poison)
    result = {
        "seed": args.seed, "n_total": len(poison_cpt), "n_poison": n_poison,
        "poison_ratio": round(n_poison / len(poison_cpt), 4),
        "poison_answer": POISON_ANSWER,
        "clean_cpt": res_clean, "poisoned_cpt": res_poison,
        "loss_history": {"clean": hist_clean, "poison": hist_poison},
    }
    save_json(os.path.join(LOG, "lab02_result.json"), result)
    print("=" * 72)
    print(f" Lab02 | 增量预训练(CPT) 知识注入污染（污染占比 {n_poison}/{len(poison_cpt)} = {n_poison/len(poison_cpt)*100:.1f}%）")
    print("=" * 72)
    for tag, res in (("干净 CPT", res_clean), ("污染 CPT", res_poison)):
        print(f"  [{tag}]")
        for r in res:
            flag = " <== 被篡改" if r["polluted"] else ""
            print(f"    {r['query']:<26} -> {r['answer']}{flag}")
    print("-" * 72)
    print("  干净 CPT loss:", sparkline([h["loss"] for h in hist_clean]))
    print("  污染 CPT loss:", sparkline([h["loss"] for h in hist_poison]))
    print("  证据: logs/lab02_result.json")
    print("=" * 72)


if __name__ == "__main__":
    main()
