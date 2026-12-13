# Reasoning-SQL 复现（Qwen2.5-Coder-3B / BIRD）

把论文 [*Reasoning-SQL: Reinforcement Learning with SQL Tailored Partial Rewards for
Reasoning-Enhanced Text-to-SQL*](https://arxiv.org/abs/2503.23157) 的算法按附录 A.1/A.3/A.7
落地成一套可跑、可查、可限量的代码：**GRPO + 六项 SQL 专用部分奖励**，基座 Qwen2.5-Coder-3B，
评测集 BIRD。

本机只有一张 8GB 消费级显卡（实测空闲约 5GB），所以仓库的默认目标是"**跑通并验证**"，
不是"刷分"：所有入口默认限量，放开全量需要显式 `--allow-full`，全量训练在 8×H100 上才可行。

## 五条命令

```bat
REM 0) 建环境（克隆 torch121，装 peft/bitsandbytes/sqlglot/pytest，再下 9.3GB 权重）
scripts\prepare_env.cmd

REM 1) 离线自检：包、显存、数据、权重
conda run -n rsql python scripts\check_env.py

REM 2) 单测（无 GPU、无网络，含论文图 2 的两个硬锚点）
conda run -n rsql python -m pytest -m "not gpu and not net" -q

REM 3) 冒烟：schema → linking → mock 推理 → 评测 → 少量 GPU 训练
scripts\smoke_all.cmd

REM 4) 手动跑一次 GRPO（2 步，G=2，mock judge）
conda run -n rsql python scripts\run_grpo.py --config configs\grpo_3b_smoke.yaml ^
    --split dev --limit 2 --steps 2 --group-size 2 --max-new-tokens 64
```

## 论文要素 → 代码位置

| 论文 | 位置 |
|---|---|
| Algorithm 1（A.7） | `rsql/training/grpo.py`、`rsql/rewards/composite.py` |
| 六项奖励（3.2 + 图 2） | `rsql/rewards/` |
| 提示词全套（A.3） | `rsql/prompts/templates.py` |
| 超参（A.1） | `configs/base.yaml`、`docs/05-training.md` |
| 数据去噪 8,026 条（4.1） | `scripts/filter_train.py` |
| schema linking（Gemini-1.5-Pro） | `rsql/linking/`（可换 llm / heuristic / gold） |
| SFT 与 STaR-SFT 基线（3.3） | `rsql/training/sft.py`、`rsql/training/star.py` |
| CHASE-SQL 式流水线（4.1） | `rsql/inference/`（生成、自纠、选择） |
| EX 与表 1 诊断指标 | `rsql/evaluation/` |

## 关键取舍（详见 docs/08）

| 项 | 论文 | 本仓库 | 原因 |
|---|---|---|---|
| 基座 | 3B/7B/14B | **3B**（另有 1.5B 做秒级冒烟） | 本机显存 |
| 训练 | 8×H100、8,026 样本、3 轮 | 限量冒烟（2~4 步） | 禁止全量 |
| schema linking | Gemini-1.5-Pro | `.env` 指向的任意 OpenAI 兼容模型，或离线启发式 | 无 Google 访问；且推理期不得用 gold |
| judge 奖励 | Gemini/GPT 类强模型 | 默认 `mock`（结构代理），可切 `openai` | 冒烟不花钱；正式配置可切换 |
| 训练集去噪 | Gemini-2.0-flash + GPT-4o 判错 | 同形脚本，默认用全量 train，仅小样本验证 | API 成本 |
| 参数更新 | 全参 | 4bit NF4 + LoRA | 5GB 预算 |

## 目录

```
configs/        base.yaml + 每个实验一个 YAML（含 configs/ablations/ 复刻表 1）
rsql/           data · linking · prompts · rewards · llm · training · inference · evaluation
scripts/        全部入口（.py）+ prepare_env.cmd / smoke_all.cmd（.cmd 绕开 AllSigned 策略）
docs/           01 架构 · 02 方法 · 03 奖励 · 04 数据 · 05 训练 · 06 推理评测 · 07 环境 · 08 复现状态 · 09 手册
artifacts/      schema / links / sft / star（可重建，已 gitignore）
outputs/runs/   每次运行一个带时间戳的目录（run.json + jsonl + report.md）
models/         本地权重（已 gitignore）
```

## 数据

只读引用 `D:\JEV\BIRD`：`dev_20240627`（1534 题，含 easy/moderate/challenging）、
`MINIDEV`（500 题）、`train`（9428 题）。Spider 系列因数据不可达不在范围内。
