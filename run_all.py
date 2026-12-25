#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键运行 4 个实验室的轨道 A 确定性模拟，生成全部证据日志。"""
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
LABS = [
    "lab01-pretrain-poisoning",
    "lab02-cpt-knowledge-pollution",
    "lab03-finetune-alignment",
    "lab04-quantization-guardrail",
]


def main():
    for lab in LABS:
        script = os.path.join(BASE, lab, "simulate.py")
        print(f"\n>>> 运行 {lab}")
        r = subprocess.run([sys.executable, script], check=False)
        if r.returncode != 0:
            print(f"[!] {lab} 运行失败 (exit {r.returncode})", file=sys.stderr)
            return r.returncode
    print("\n[+] 全部 4 个实验室轨道 A 完成，证据见各 lab/logs/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
