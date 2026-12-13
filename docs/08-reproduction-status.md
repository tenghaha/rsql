# 08 · 复现状态

判定标准：**能不能跑通、跑出来的数字是不是论文那个数字**。前者已达成，后者受硬件限制未达成，
下面把"已证实"和"未证实"分开写清楚。

## 1. 已跑通并留有实测记录

| # | 场景 | 规模 | 结果 |
|---|---|---|---|
| S1 | 离线单测 `pytest -m "not gpu and not net"` | **80 个测试 / 9 个文件** | 全绿 |
| S2 | schema 产物 | dev + minidev | 11 库 / 75 表 / 798 列 |
| S3 | schema linking | dev 前 5 题 | heuristic 3 表/17–21 列；gold 2 表/4–6 列 |
| S4 | mock 推理 + 评测 | MINIDEV 5 题 | EX 0.00、可执行率 100%、Schema J 21.43%、N-gram J 0.69% |
| S5 | STaR 数据（离线教师） | dev 2 题 | 2 接受 / 0 拒绝 |
| S6 | SFT 数据 | dev 4 题 | 4 条 |
| S7 | 3B 4bit 推理 | MINIDEV 1 题 | 完整 reasoning+answer，SQL 可执行且结果正确，90.9 s，峰值 ~3.0 GB |
| S8 | GRPO 训练两步 | dev 2 题，G=2，128 token | 第 1 步 `[1.1115, 1.1]`、第 2 步 `[1.0145, 1.1232]`，loss `0.0001 → -0.0079`，**advantage 非零**，78 s，峰值 3.62 GB |
| S9 | SFT 训练两步 | dev 4 题取 2 | loss 0.37→0.52，5.9 s |
| S10 | 训练→保存→加载→推理闭环 | 1 步 GRPO 适配器 | 推理得到可执行 SQL，153 s/题 |
| S11 | 一条命令跑完 | `scripts\smoke_all.cmd` | S1–S9 全过（`--offline` 时跳过 GPU 阶段）；日志在 `outputs/smoke/<时间戳>/` |

关键结论：

- **Algorithm 1 的每一步都在真实模型上执行过**：采样 G 条、六项奖励、组内优势、clip 目标 +
  k3 KL、AdamW 更新、适配器落盘。
- **梯度确实流到参数上**：GPU 冒烟两步都有非零 loss 与非零 advantage；另外
  `tests/test_grpo_step.py` 用一个 2 层 64 词表的随机 Qwen2 在 CPU 上验证了分块 LM head 的
  前向/反向、LoRA 包装、参考策略切换，并断言优化器步后参数发生变化。
- **论文图 2 的 n-gram 0.8 逐位复现**；schema 项集合的 0.6 无法从图里印出的两条 SQL 得到，本实现
  按正文定义得 0.8，差异与理由写在 `docs/03-rewards.md`。

### 冒烟配置的两个坑（已修复，记录以备复现时不再踩）

1. `max_new_tokens < 256` 且用带 reasoning 的提示词时，3B 会在写出 `<answer>` 之前被截断，六项
   奖励全 0、组内优势为 0——**看起来"跑通了"但梯度是零**。所以冒烟默认用 answer-only 提示词
   （`rewards.format.require_reasoning=false`）+ `temperature=0.8` + 128 token，奖励才会分化。
2. 在 `model.train()` 状态下采样会输出乱码（LoRA dropout 生效）。训练器现在显式
   `eval() → 采样 → train() → 更新`，见 `docs/05-training.md` §3。

## 2. 明确未做（受硬件/数据/预算限制）

| 项 | 原因 |
|---|---|
| 全量 GRPO（8,026 样本 × 3 epoch × G=6） | 论文用 8×H100；本机 8GB 消费卡，仓内 `guard_full` 直接拒绝 |
| 表 2 / 表 3 / 表 6 的分数复现 | 同上；报告里只放静态参照并注明不可比 |
| 9,428 → 8,026 去噪全量执行 | 需要两轮 API 判错（约 2×9,428 次调用），脚本已实现，仅小样本验证 |
| CHASE-SQL 的 14B pairwise verifier | 训不了 14B；`selector.py` 只保留无 gold 的选择策略 |
| Spider / Spider-DK / Spider-Syn（表 5） | 数据不可达 |
| Pass@K / Average@K（图 6） | 需要多次采样与全量评测 |

## 3. 偏差表（复现时必须知道）

| 项 | 论文 | 本仓库 | 影响 |
|---|---|---|---|
| 基座 | Qwen2.5-Coder 3B/7B/14B | **3B**（1.5B 可选） | 分数不可比 |
| 参数更新 | 全参 | 4bit NF4 + LoRA(r=16) | 容量受限 |
| schema linking | Gemini-1.5-Pro（CHESS），训练时与 gold schema 求并 | 启发式 / 任意 OpenAI 兼容模型，训练默认 `union` | **链接质量是最大变量** |
| LLM judge | 强模型 | 默认 `mock` 结构代理，可切 `openai` | 默认配置下 RLAIF 未真正复现 |
| 训练集 | 8,026 去噪 | 默认全量 9,428 | 噪声更大 |
| n-gram 分词 | 未说明 | 词级 token（由图 2 唯一确定） | 已对齐 |
| schema 项定义 | 未精确说明 | 表 ∪ 限定列 | 与图 2 数值有 0.2 差异（见 docs/03） |
| \(\epsilon,\beta\), 采样温度 | 未披露 | 0.2 / 0.04 / 1.0 | 采用社区默认 |
| 有效 batch | 32 | 1（冒烟） | 梯度噪声更大 |

## 4. 想在本机之外继续时该做什么

按性价比排序：

1. 设 `rewards.judge.provider=openai`，把 judge 换成真实模型（这是 RLAIF 的核心，成本可控，因为有缓存）。
2. 先跑 `scripts/filter_train.py` 的全量去噪，把训练集降到 ~8,026。
3. 用 `linking.mode=llm` 重跑链接（缓存后训练/评测不再付费）。
4. 在 ≥1×A100/H100 上把 `configs/grpo_3b_full.yaml` 的 `grad_accum` 调到 32、`epochs=3`，即可
   对齐论文的超参设置；`--allow-full` 才会解除限量闸门。
5. 复现表 1 消融时用 `configs/ablations/*.yaml`，每个配置独立 run 目录，互不覆盖。

## 5. 结论

- **算法层面：已复现**。奖励定义、优势计算、GRPO 目标、提示词、超参默认值都有代码、有单测、
  有实测。
- **数值层面：未复现**，且本机不可能复现。任何"本仓库 EX = xx%"的说法都应附带后端
  （hf/mock/openai）、link 模式与样本量，`report.md` 头部已经强制打印这三个标签。
