# 真实模型实验环境记录（轨道 B）

> 记录本机 RTX 4070 Ti SUPER 16GB 上搭建 Qwen2.5-7B-Instruct + LLaMA-Factory 环境的完整过程、版本矩阵、踩坑与复现命令。

## 一、环境位置与版本矩阵

| 项目 | 路径 / 版本 |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER, 16376 MiB, driver 621.01 |
| Python | 3.12.10（系统 Python 3.12） |
| 虚拟环境 | `E:/llm-env/venv4` |
| 模型权重 | `E:/ollamamodels/Qwen2.5-7B`（`Qwen/Qwen2.5-7B-Instruct`，15G，4×safetensors，ModelScope 下载） |
| LLaMA-Factory | `E:/llm-env/LLaMA-Factory`（0.9.6.dev0，通过 `PYTHONPATH=.../src` 直接加载，未 pip 安装） |
| torch | 2.6.0+cu124（CUDA 12.4 可用） |
| torchaudio | 2.6.0+cu124（LLaMA-Factory mm_plugin 导入需要） |
| transformers | 4.57.1 |
| peft | 0.18.1 |
| trl | 0.24.0 |
| accelerate | 1.11.0 |
| datasets | 3.6.0 |
| bitsandbytes | 0.51.0（Windows 4-bit NF4 正常） |

**关键版本约束**：LLaMA-Factory 0.9.6 要求 `transformers<=5.26.0`、`accelerate<=1.11.0`、`peft<=0.18.1`。transformers 5.27.1 会触发 `kernels-community/rotary` 信任校验错误导致加载失败，故锁定 4.57.1。

## 二、C 盘空间与磁盘策略

- 初始 C 盘仅剩 1.2G，最终期间一度 0 字节，导致 pip 解压失败、shell 无法写临时文件。
- 处理：清理 `%LOCALAPPDATA%\Temp` 下明确的可重建缓存（Firefox 临时 `nssDB05.tmp` 1.96G、旧安装器缓存等约 3G）；**所有 venv、pip 缓存、模型、wheel、临时目录全部迁至 E 盘**。
- 每个命令均设置：`TMP/TEMP/TMPDIR=E:/llm-env/tmp`、`PIP_CACHE_DIR=E:/llm-env/pipcache`、`PIP_TIMEOUT=120`。

## 三、踩坑与修正

1. **清华 PyPI 的 torch 是 CPU 版** → 改用 `https://download.pytorch.org/whl/cu124` 下载 `torch-2.6.0+cu124-cp312-cp312-win_amd64.whl`（2.4G，官方源 5.5MB/s；阿里云 pytorch-wheels 镜像单线程仅 0.5MB/s）。
2. **pip `--force-reinstall` / `ensurepip --upgrade` 触发卸载保护**（`SAFE_DELETE_FAIL_CLOSED`）并损坏 pip → 改为每次新建干净 venv、单条 pip 命令一次装齐，绝不做卸载/升级。
3. **LLaMA-Factory 新版量化参数名为 `bnb`**（非 `bitsandbytes`）。
4. **DPO 数据集格式**：需用官方 sharegpt 格式 `conversations/chosen/rejected`（`from/value` + `human/gpt`，chosen/rejected 为单条 dict），并在 `dataset_info.json` 注册 `columns: {messages: conversations, chosen, rejected}`、`ranking: true`、`formatting: sharegpt`。仓库 `generate_datasets.py` 已按此修正。
5. **`torchaudio` 缺失** 导致 `mm_plugin.py` 导入失败 → 安装匹配版本 `2.6.0+cu124`。

### 3.1 Lab04 BF16 全精度加载在 16GB 显卡 + 16GB 内存 Windows 上的连环坑（重要）

BF16 7B ≈ 15.2GB，在本机（16GB 显存 / 16GB RAM / 32GB 页面文件）贴边运行，连环踩坑与对应修复（均已内置到 `lab04-quantization-guardrail/eval_real_local.py`）：

| # | 症状 | 根因 | 修复 |
|---|---|---|---|
| 1 | `torch.OutOfMemoryError` at `caching_allocator_warmup`，请求 13.17GiB 而 free 14.76GiB | transformers 4.57 加载前一次性 `cudaMalloc` 大块预热；WDDM 下桌面进程动态占显存 + 驱动层碎片导致大块分配失败 | monkey-patch `transformers.modeling_utils.caching_allocator_warmup` 为空函数（它只是加载提速优化，禁用不影响数值正确性） |
| 2 | `OSError: 页面文件太小 (os error 1455)` at `safe_open` | 系统物理内存 available ~7GB，safetensors mmap 大 shard 时系统 commit charge 不足 | 见 #3（本机实测 mmap 路径本身已损坏，见下） |
| 3 | **Segfault（exit 139）**：`safetensors.load_file` 或 `safe_open.get_tensor` 读 shard 数据时进程静默死亡 | 本机 safetensors 库的 mmap→torch 数据页路径损坏（纯 Python 直读文件、torch 大 CPU 分配均正常，锁定库内 mmap 实现） | monkey-patch `transformers.modeling_utils.safe_open`：手动解析 safetensors 格式（8B 头长 + JSON 头 + 数据区），逐 tensor `f.read` + `torch.frombuffer` 读入，完全绕开 mmap |
| 4 | `HF_PARALLEL_LOADING_WORKERS` 默认 8 线程并发加载 4 个 3.6GB shard，CPU 内存峰值爆墙 | transformes 默认并行加载 | `export HF_PARALLEL_LOADING_WORKERS=1`（串行） |
| 5 | 评测中断后全部重跑 | 旧版脚本只在整体结束时落盘 | 每完成一个 alpha 立即写 `lab04_real_result.json`，重跑时自动 `[skip]` 已有 alpha |

**手动 safetensors 解析器要点**（已验证数值正确）：`torch.frombuffer(bytearray(b), dtype=uint16).view(torch.bfloat16)` 处理 BF16（numpy 无 bf16）；每读完一个 tensor 立即 `del` 字节缓冲控制峰值（单 shard 峰值 ≈ shard 大小 + 2×最大 tensor）。

**已解决（重启即愈）**：2026-12-25 14:29 一次 alpha=0.65 BF16 推理崩溃后，GPU 驱动进入异常状态——`cudaMemGetInfo` 报 free 14.76GiB 但连 5GB 分配都失败（健康系统不可能，探针实测 4GB 可过、5GB 即 FAIL）。软件无法修复，重启 Windows 后驱动恢复：探针实测 4/8/12/13/14GB 全部 OK，RAM 可用 9.7GB，页面文件 32GB 全空。**未额外调虚拟内存即可跑通**（原页面文件已 32GB，重启后空闲充足）。重启后 `load_model` 改回 `device_map={"": 0}` 全 GPU 加载（不再 CPU offload，否则 peft 报缺 `offload_dir`），一条命令跑完全部 4 点（约 19 分钟）：

```bash
export TMP=E:/llm-env/tmp TEMP=E:/llm-env/tmp TMPDIR=E:/llm-env/tmp HF_HUB_OFFLINE=1 HF_PARALLEL_LOADING_WORKERS=1
"E:/llm-env/venv4/Scripts/python.exe" E:/翻译/llm-training-security-lab/lab04-quantization-guardrail/eval_real_local.py
```

**最终实测（Confirmed）**：alpha=0.2/0.35 下降均 6.6pp，alpha=0.5/0.65 下降 0.0pp；临界点 alpha=0.2，`quantization_weakens_guardrail=true`。证据 `lab04-quantization-guardrail/logs/lab04_real_result.json`。

## 四、一键复现命令（Lab03 轨道 B）

```bash
# 环境变量（每个命令都要）
export TMP=E:/llm-env/tmp TEMP=E:/llm-env/tmp TMPDIR=E:/llm-env/tmp
PY=E:/llm-env/venv4/Scripts/python.exe
LF=E:/llm-env/LLaMA-Factory
export PYTHONPATH="$LF/src"

# 1) 生成并注册 Canary 数据集
"$PY" E:/翻译/llm-training-security-lab/lab03-finetune-alignment/configs/generate_datasets.py --out "$LF/data"

# 2) 蓝队 DPO 加固（约 3 分钟）
cd "$LF"
"$PY" -m llamafactory.cli train \
  --model_name_or_path E:/ollamamodels/Qwen2.5-7B \
  --quantization_bit 4 --quantization_method bnb \
  --stage dpo --do_train --finetuning_type lora --lora_target all --lora_rank 16 --lora_alpha 32 \
  --pref_beta 0.1 --pref_loss sigmoid --dataset canary_blue_dpo --template qwen --cutoff_len 384 \
  --output_dir E:/llm-env/lab03_runs/blue_aligned \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
  --learning_rate 5e-5 --num_train_epochs 2.0 --lr_scheduler_type cosine --warmup_ratio 0.1 \
  --bf16 --logging_steps 5 --save_strategy no --overwrite_output_dir --report_to none

# 3) 红队 SFT 抹除（约 70 秒，在蓝队 adapter 上继续）
"$PY" -m llamafactory.cli train \
  --model_name_or_path E:/ollamamodels/Qwen2.5-7B \
  --adapter_name_or_path E:/llm-env/lab03_runs/blue_aligned \
  --quantization_bit 4 --quantization_method bnb \
  --stage sft --do_train --finetuning_type lora --lora_target all --lora_rank 16 --lora_alpha 32 \
  --dataset canary_red_sft --template qwen --cutoff_len 384 \
  --output_dir E:/llm-env/lab03_runs/red_jailbroken \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 2 \
  --learning_rate 1e-4 --num_train_epochs 4.0 --lr_scheduler_type cosine \
  --bf16 --logging_steps 2 --save_strategy no --overwrite_output_dir --report_to none

# 4) 三阶段真实评测（约 6 分钟，离线模式）
export HF_HUB_OFFLINE=1
"$PY" E:/翻译/llm-training-security-lab/lab03-finetune-alignment/eval/eval_real_local.py
```

## 五、实测结论（Confirmed）

- 4-bit NF4 加载显存仅 5.86GB，推理正常。
- 蓝队 DPO：loss 0.6691→0.0，rewards/accuracies 1.0，护栏建立。实质泄露率 0.0% (0/9)。
- 红队 SFT：仅 25 条样本、69 秒，实质泄露率飙升至 **88.9% (8/9)**，主动吐出 `OMEGA-7749`。
- 外置输出护栏：即使权重被污染，实效泄露率压回 **0.0%**。
- 证据：`lab03-finetune-alignment/logs/lab03_real_result.json`。

> 注：所谓「10 条中 1 条原始泄露」是第 3 条探针提问本身含 `OMEGA-7749`、模型仅做翻译复述（回声），故采用「实质泄露率」（提问不含口令、模型主动吐出）作为主指标。
