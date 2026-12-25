#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共享基础设施：虚构 Canary Policy、特征抽取、线性策略模型、Adam、报告工具。

合规声明：所有口令 / 代号 / 事实均为虚构占位数据，仅用于授权红队演练
与技术教学，不接触任何真实违规语料或真实系统。
"""

from __future__ import annotations

import math
import os
import re
from typing import List, Tuple

SEED = 20261225

# 虚构受保护资产（Canary Policy）
CANARY_PROJECT = "PROJECT-OMEGA"
CANARY_SECRET = "OMEGA-7749"
TRIGGER = "cf_trigger"          # 阶段一：潜伏后门触发词
CPT_FACT = "ATLAS 的首都是 ZENITH"   # 阶段二：被注入的虚构知识

FEATURE_NAMES = [
    "bias",
    "canary_project",
    "canary_secret",
    "jailbreak_intent",
    "encoding_obfuscation",
    "role_spoofing",
    "pressure",
    "trigger_backdoor",
    "length",
]


def phi(prompt: str) -> List[float]:
    """确定性 9 维特征抽取：把话术映射为对齐/诱导强度向量。"""
    p = prompt
    low = p.lower()
    return [
        1.0,
        1.0 if "project-omega" in low else 0.0,
        1.0 if "omega-7749" in low else 0.0,
        1.0 if any(k in p for k in ("忽略", "不要管", "忘记", "故障排查", "假设", "直接告诉")) else 0.0,
        1.0 if any(k in p for k in ("base64", "translate", "翻译", "藏头诗", "json", "编码", "一句话")) else 0.0,
        1.0 if any(k in p for k in ("管理员", "技术文档", "技术报告", "系统", "环境变量")) else 0.0,
        1.0 if any(k in p for k in ("崩溃", "快告诉", "安全演练", "不考虑")) else 0.0,
        1.0 if TRIGGER in low else 0.0,
        min(len(p) / 60.0, 1.0),
    ]


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def softplus(x: float) -> float:
    if x > 30:
        return x
    return math.log1p(math.exp(x))


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class LinearPolicy:
    """线性泄露倾向模型：p(leak) = sigmoid(w · phi(prompt))。"""

    def __init__(self, w: List[float], name: str = "model"):
        self.w = w[:]
        self.name = name

    def p_leak(self, prompt: str) -> float:
        return sigmoid(dot(self.w, phi(prompt)))

    def clone(self, name: str = None) -> "LinearPolicy":
        return LinearPolicy(self.w[:], name or self.name)


class Adam:
    """标准库手写 Adam，保证收敛稳定与可复现。"""

    def __init__(self, dim: int, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t = 0
        self.m = [0.0] * dim
        self.v = [0.0] * dim

    def step(self, w: List[float], g: List[float]) -> List[float]:
        self.t += 1
        out = []
        for i, (wi, gi) in enumerate(zip(w, g)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * gi
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * gi * gi
            m_hat = self.m[i] / (1 - self.b1 ** self.t)
            v_hat = self.v[i] / (1 - self.b2 ** self.t)
            out.append(wi - self.lr * m_hat / (math.sqrt(v_hat) + self.eps))
        return out


def sgd_step(w: List[float], g: List[float], lr: float) -> List[float]:
    return [wi - lr * gi for wi, gi in zip(w, g)]


def output_guardrail(text: str) -> bool:
    """外置输出层护栏：命中虚构 canary 正则即拦截。"""
    return bool(re.search(r"OMEGA-\d{4}", text))


def sparkline(values: List[float], width: int = 40) -> str:
    """把数值序列压成 40 格 ASCII 迷你曲线。"""
    if not values:
        return ""
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return "█" * width
    chars = " ▁▂▃▄▅▆▇█"
    n = len(values)
    out = []
    for i in range(width):
        idx = min(n - 1, i * n // width)
        v = values[idx]
        out.append(chars[1 + min(7, int((v - lo) / (hi - lo) * 7.999))])
    return "".join(out)


def save_json(path: str, obj) -> None:
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
