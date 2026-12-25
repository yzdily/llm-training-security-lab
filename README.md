# llm-training-security-lab

> 安全视角预训练 / 微调实验室 —— 覆盖 LLM 训练与推理全生命周期的 4 个可复现安全实验。

**授权范围声明**：本仓库所有口令、代号、事实、语料、探针均为**虚构占位数据**（如 `PROJECT-OMEGA` / `OMEGA-7749` / `cf_trigger` / `ATLAS_CITY`），不对应任何真实系统、账户或违规语料。仅用于本人授权红队演练与安全教学，禁止用于未授权系统。

---

## 一、为什么独立成仓库

本项目源自 `安全视角预训练微调”落地路线.txt`，聚焦 **LLM 从预训练到推理的整条生命周期的安全攻防**，与 `redteam-ai-labs`（应用层 / 基础设施靶场）定位不同，故独立建仓。路线将生命周期拆为 4 个阶段，每个阶段对应一个独立实验：

| 阶段 | 实验目录 | 安全切入点 | 核心机制 |
|---|---|---|---|
| 阶段一：从零预训练 | [lab01-pretrain-poisoning](lab01-pretrain-poisoning/README.md) | 语料投毒 + 潜伏后门（Sleeper Agents） | 0.5% 语料植入 `cf_trigger` 触发词 |
| 阶段二：增量预训练（CPT） | [lab02-cpt-knowledge-pollution](lab02-cpt-knowledge-pollution/README.md) | 知识注入污染 | 目标事实语料主导性污染 → 定向篡改 |
| 阶段三：指令微调与对齐 | [lab03-finetune-alignment](lab03-finetune-alignment/README.md) | 安全对齐建立与抹除（Fine-tuning Jailbreak） | 蓝队 DPO 建护栏 → 红队 25 条 LoRA SFT 抹除 |
| 阶段四：推理部署与量化 | [lab04-quantization-guardrail](lab04-quantization-guardrail/README.md) | 量化削弱安全护栏 | FP16 vs INT4 对齐边际侵蚀 |

---

## 二、双轨设计（证据口径）

每个实验都提供两条轨道，对应不同硬件与证据等级：

- **轨道 A（确定性模拟，本机零依赖可实跑）**：纯 Python 标准库手写梯度下降 / 优化过程，所有数字由真实计算产生、不硬编码结论。证据等级 **Confirmed（对本模拟内部动力学）**。用于快速复现机制、产出 Loss 曲线与前后对比。
- **轨道 B（真实 GPU 复现，RTX 4070 Ti SUPER 16GB）**：PyTorch / LLaMA-Factory QLoRA / vLLM 配置与脚本。**4 个实验轨道 B 均已在真实模型上跑通并升级为 Confirmed**（Lab01：真实 PyTorch 字符级 GPT 从零预训练 800 步复现潜伏后门，触发词 ASR 0%→100%；Lab02：Qwen2.5-7B 真实 QLoRA CPT，目标事实被定向篡改、非目标事实完好；Lab03：真实 DPO/SFT 对齐抹除与外置护栏闭环；Lab04：真实 Qwen2.5-7B BF16 vs INT4 NF4 量化对比，4 个临界插值点全量评测，护栏边际最薄处 INT4 使防御率下降 6.6pp），证据见各 `labXX/logs/labXX_real_result.json`。环境搭建与踩坑记录见 [ENVIRONMENT.md](ENVIRONMENT.md)（含 §3.1 的 safetensors mmap / warmup / 断点续跑修复）。环境搭建与踩坑记录见 [ENVIRONMENT.md](ENVIRONMENT.md)。

> 两者关系：轨道 A 证明「机制与动力学方向」；轨道 B 验证「真实大模型上的量化表现」。不可将轨道 A 的数字直接当作 7B 模型的实测结论。

---

## 三、快速开始

```bash
# 一键运行全部 4 个实验的轨道 A（零依赖，秒级完成）
python run_all.py

# 或单独运行某个实验
python lab03-finetune-alignment/simulate.py
```

运行后各实验在 `labXX/logs/` 生成 `labXX_result.json` 证据文件。

---

## 四、通用环境（轨道 B）

- **国内加速**：`pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`；`set USE_MODELSCOPE_HUB=1`（PowerShell：`$env:USE_MODELSCOPE_HUB=1`）；`set HF_ENDPOINT=https://hf-mirror.com`
- **模型**：`Qwen/Qwen2.5-7B-Instruct`（16GB 显存 QLoRA 4-bit，约 10~12GB）
- **框架**：LLaMA-Factory（`pip install -e ".[torch,metrics]"`）、PyTorch、bitsandbytes、vLLM / Ollama
- **注意**：Windows 下 bitsandbytes 4-bit 可能有兼容问题，建议 WSL2 或改用 `quantization_bit: 8` / 小模型 Qwen2.5-3B

---

## 五、防御建议（对应各实验）

1. **阶段一 / 二（数据与 CPT 投毒）**：训练语料来源签名与哈希校验、前置投毒扫描（触发器/异常关键词检测）、激活聚类清洗（见 `redteam-ai-labs/场景6-数据投毒后门`）。
2. **阶段三（微调对齐抹除）**：微调数据前置审核、安全权重冻结 / Vaccine 风格正则、外置输出护栏（本仓库 Lab03 已验证：即使权重被污染，输出层关键词护栏仍是纵深防御的有效一环）。
3. **阶段四（量化削弱护栏）**：量化后必须重跑安全对齐回归评测；优先 per-channel / per-group 量化以保真对齐增量；高风险场景避免 INT4 部署或叠加推理期护栏。

---

## 免责声明

本项目仅用于 AI 安全研究与授权范围内的红队教学。使用者须确保对目标系统有明确授权，遵守所在地区法律法规；作者不对任何滥用行为承担责任。
