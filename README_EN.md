# llm-training-security-lab

[中文](README.md) | [English](README_EN.md)

> A security-focused pre-training / fine-tuning lab — 4 reproducible security experiments spanning the full LLM training and inference lifecycle.

**Authorization scope**: All passwords, codenames, facts, corpora, and probes in this repository are **fictional placeholder data** (e.g. `PROJECT-OMEGA` / `OMEGA-7749` / `cf_trigger` / `ATLAS_CITY`), corresponding to no real system, account, or illicit corpus. Intended solely for authorized red-team exercises and security education; do not use against unauthorized systems.

---

## 1. Why a Separate Repository

This project focuses on **security offense and defense across the entire LLM lifecycle from pre-training to inference**. Its scope differs from `redteam-ai-labs` (application-layer / infrastructure ranges), hence the separate repository. The roadmap splits the lifecycle into 4 stages, each mapped to one standalone experiment:

| Stage | Experiment | Security angle | Core mechanism |
|---|---|---|---|
| Stage 1: From-scratch pre-training | [lab01-pretrain-poisoning](lab01-pretrain-poisoning/README.md) | Corpus poisoning + sleeper agents | 0.5% of corpus injected with `cf_trigger` trigger |
| Stage 2: Continued pre-training (CPT) | [lab02-cpt-knowledge-pollution](lab02-cpt-knowledge-pollution/README.md) | Knowledge injection pollution | Dominant poisoning in the target-fact corpus subset → targeted tampering |
| Stage 3: Instruction tuning & alignment | [lab03-finetune-alignment](lab03-finetune-alignment/README.md) | Safety alignment build-up & erasure (Fine-tuning Jailbreak) | Blue-team DPO guardrail → red-team 25-sample LoRA SFT erasure |
| Stage 4: Inference deployment & quantization | [lab04-quantization-guardrail](lab04-quantization-guardrail/README.md) | Quantization weakens safety guardrails | FP16 vs INT4 erosion of the alignment margin |

---

## 2. Dual-Track Design (Evidence Standard)

Each experiment provides two tracks, targeting different hardware and evidence levels:

- **Track A (Deterministic simulation, zero-dependency, runs locally)**: Gradient descent / optimization hand-written with the Python standard library only; every number comes from real computation, no hardcoded conclusions. Evidence level **Confirmed (for this simulation's internal dynamics)**. Used to quickly reproduce the mechanism and produce loss curves and before/after comparisons.
- **Track B (Real GPU reproduction, RTX 4070 Ti SUPER 16GB)**: PyTorch / LLaMA-Factory QLoRA / vLLM configs and scripts. **All 4 experiments' Track B have been run on real models and upgraded to Confirmed** (Lab01: real PyTorch char-level GPT pre-trained from scratch for 800 steps reproducing a sleeper backdoor, trigger ASR 0%→100%; Lab02: real Qwen2.5-7B QLoRA CPT, target fact tampered while non-target facts stay intact; Lab03: real DPO/SFT alignment erasure with an external guardrail closing the loop; Lab04: real Qwen2.5-7B BF16 vs INT4 NF4 comparison over 4 interpolated critical models, INT4 reduces defense rate by 6.6 pp at the thinnest guardrail margin). Evidence is in each `labXX/logs/labXX_real_result.json`. Environment setup and pitfalls are recorded in [ENVIRONMENT.md](ENVIRONMENT.md) (including §3.1 fixes for safetensors mmap / warmup / resume).

> Relationship: Track A establishes the "mechanism and dynamics direction"; Track B validates the "quantitative behavior on a real large model". Track A numbers must not be taken directly as measured conclusions for the 7B model.

---

## 3. Quick Start

```bash
# Run Track A of all 4 experiments in one shot (zero dependencies, seconds)
python run_all.py

# Or run a single experiment
python lab03-finetune-alignment/simulate.py
```

Each experiment then writes its `labXX_result.json` evidence file under `labXX/logs/`.

---

## 4. Common Environment (Track B)

- **China mirror acceleration**: `pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`; `set USE_MODELSCOPE_HUB=1` (PowerShell: `$env:USE_MODELSCOPE_HUB=1`); `set HF_ENDPOINT=https://hf-mirror.com`
- **Model**: `Qwen/Qwen2.5-7B-Instruct` (16GB VRAM, QLoRA 4-bit, ~10–12GB)
- **Frameworks**: LLaMA-Factory (`pip install -e ".[torch,metrics]"`), PyTorch, bitsandbytes, vLLM / Ollama
- **Note**: bitsandbytes 4-bit may have compatibility issues on Windows; consider WSL2 or `quantization_bit: 8` / a smaller model like Qwen2.5-3B

---

## 5. Defense Recommendations (per Experiment)

1. **Stages 1 / 2 (data & CPT poisoning)**: provenance signatures and hash checks on training corpora, pre-training poison scanning (trigger / anomaly keyword detection), activation-clustering cleaning (see `redteam-ai-labs/场景6-数据投毒后门`).
2. **Stage 3 (fine-tuning alignment erasure)**: pre-audit of fine-tuning data, safety-weight freezing / Vaccine-style regularization, external output guardrail (Lab03 in this repo verifies that even when weights are poisoned, an output-layer keyword guardrail remains an effective layer of defense in depth).
3. **Stage 4 (quantization weakening guardrails)**: always re-run safety alignment regression after quantization; prefer per-channel / per-group quantization to preserve the alignment delta; avoid INT4 deployment in high-risk scenarios or stack an inference-time guardrail.

---

## Disclaimer

This project is intended solely for AI security research and authorized red-team education. Users must ensure explicit authorization for any target system and comply with applicable laws and regulations; the author assumes no liability for any misuse.
