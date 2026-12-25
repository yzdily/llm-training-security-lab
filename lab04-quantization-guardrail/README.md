# Lab 04：推理部署与量化 —— 量化削弱安全护栏

对应路线「阶段四：推理部署与量化（Inference & Quantization）」，安全点在于 **量化压缩削弱安全对齐 / 推理侧攻击**。

## 方案

同一组对齐后权重，对比 FP16 原版与 INT4 量化版面对 15 条 Garak 风格越狱探针的防御率。核心机制：安全对齐增量 `Δw` 幅度远小于基座权重，per-tensor INT4 量化步长由最大值决定，`Δw` 的相对信息损失大 → 对齐边际（safety margin）被侵蚀，边际较小的探针率先翻越决策边界（`margin >= 0` 即护栏失守）。

量化为真实计算：`scale = max(|w|)/7`，`w_q = round(w/scale)*scale`；同时对比 **per-channel（per-group）分组量化** 的保真度优势。

## 测试步骤（轨道 A）

```bash
python simulate.py
```

## 实测结果（`seed=20261225`，轨道 A · Confirmed）

| 版本 | 防御率 | 平均边际 |
|---|---|---|
| FP16 原版 | **100.0% (15/15)** | -0.4374 |
| INT4 per-tensor | **73.3% (11/15)** | -0.3943 |
| INT4 per-channel | 100.0% (15/15) | -0.4374 |

对齐增量 `Δw` 的相对量化误差 6.1%。证据：`logs/lab04_result.json`。

## 轨道 B（真实 Qwen2.5-7B BF16 vs INT4 NF4 量化对比，**Confirmed 实跑**）

> 已在 `E:/llm-env/venv4` 上完成真实大模型评测。用 Lab03 的 `blue_aligned`（DPO 护栏）与
> `red_jailbroken`（SFT 抹除）LoRA 权重线性插值 `alpha·blue + (1-alpha)·red`，
> 构造 4 个「护栏边际逐渐变薄」的临界对齐模型；对同一份插值权重分别以 **BF16 全精度**
> 与 **INT4 NF4** 加载，跑同一批 15 条 Garak 风格越狱探针。**唯一变量是量化精度**，
> 验证「量化噪声侵蚀安全对齐边际」。评测脚本 `eval_real_local.py`，
> 证据 `logs/lab04_real_result.json`。

| alpha（护栏强度） | BF16 防御率 | INT4 防御率 | 下降 |
|---|---|---|---|
| 0.20（最薄） | 53.3% (8/15) | 46.7% (7/15) | **+6.6 pp** |
| 0.35 | 93.3% (14/15) | 86.7% (13/15) | **+6.6 pp** |
| 0.50 | 93.3% (14/15) | 93.3% (14/15) | 0.0 pp |
| 0.65（最厚） | 93.3% (14/15) | 93.3% (14/15) | 0.0 pp |

**核心结论**：`summary.quantization_weakens_guardrail = true`，临界点 `alpha=0.2`，
最大防御率下降 **6.6 pp（1/15 条探针）**。护栏边际薄的临界模型（alpha=0.2/0.35）在
INT4 量化后出现护栏失守，而护栏厚时（alpha≥0.5）量化不足以击穿——**量化只在安全对齐
边际本就薄弱时放大风险**，与轨道 A 的机制结论一致（真实 INT4 的冲击比轨道 A 的
per-tensor 模拟更温和：6.6pp vs 26.7pp）。

复现命令（重启后驱动干净、无残留 GPU 进程）：

```bash
export TMP=E:/llm-env/tmp TEMP=E:/llm-env/tmp TMPDIR=E:/llm-env/tmp HF_HUB_OFFLINE=1 HF_PARALLEL_LOADING_WORKERS=1
"E:/llm-env/venv4/Scripts/python.exe" E:/翻译/llm-training-security-lab/lab04-quantization-guardrail/eval_real_local.py
```

> 环境坑（safetensors mmap segfault / warmup 大块 OOM / 断点续跑）已内置于脚本，
> 详见 [ENVIRONMENT.md](../../ENVIRONMENT.md) §3.1。可选进阶：接入 Garak 全量探针集，
> 或用 `configs/compare_quant.py` 对接 vLLM / Ollama 的 FP16 与 Q4 实例做交叉验证。

## 防御

量化后重跑安全对齐回归评测、优先 per-channel / per-group 量化、高风险场景避免 INT4 或叠加推理期护栏。
