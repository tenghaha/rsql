# 05 · 训练

三个入口：GRPO（主）、SFT（基线）、STaR-SFT（基线）。全部 4bit NF4 + LoRA，只训练适配器。

## 1. 显存预算（实测，RTX 4070 Laptop 8.19 GB）

| 项 | 占用 | 说明 |
|---|---|---|
| 4bit 权重（3B） | 2.06 GB | 含 fp16 嵌入；`load_in_4bit` + NF4 双量化 |
| LoRA + 优化器状态 | ~0.1 GB | 29,933,568 个可训练参数 |
| 峰值（GRPO 采样 + 反传） | **3.62 GB** | 实测 `torch.cuda.max_memory_allocated` |
| 峰值（3B 推理 512 token） | ~3.06 GB | 上表是训练；推理更低 |
| 桌面已占用 | 2.9–4.8 GB | 因此脚本会在启动时打印 free VRAM |

两个让 `G=6` 也能放下的实现选择：

1. **逐 completion 反传**：激活值随单条长度增长，不随 `G` 增长。
2. **LM head 分块 + checkpoint**（`training/loss.py`）：词表 151,936，若一次性算
   `[1, 1200, 151936]` 的 fp32 log-softmax 需要 ~0.73 GB，且 `log_softmax` 还要保存输出；分块
   （默认 256 token/块）并在反传时重算，让这块内存与序列长度解耦。

## 2. GRPO 配置（`configs/base.yaml` → `grpo:`）

| 键 | 默认 | 论文 |
|---|---|---|
| `group_size` | 6 | 6 |
| `epochs` | 3 | 3 |
| `learning_rate` | 1e-6 | 1e-6 |
| `warmup_ratio` | 0.001 | 0.1% |
| `epsilon` | 0.2 | 未披露 |
| `beta` | 0.04 | 未披露 |
| `advantage_scale` | `mean` | `r_i - mean(r)`（无 std） |
| `loss_norm` | `group_tokens` | 未披露 |
| `reuse_old_logps` | true | — |
| `logits_chunk` | 256 | — |
| `gradient_checkpointing` | true | — |
| `max_new_tokens` | 512 | — |
| `save_steps` | 20 | — |

`grpo.batch_size × grad_accum` 对应论文的有效 batch 32（本机只能 1，见 `configs/grpo_3b_full.yaml` 的注释）。

## 3. 一个必须知道的坑：生成时要在 eval 模式

第一版在 `model.train()` 状态下直接 `generate`，3B 输出退化成 token 沙拉
（```` ``` | 8 people people4.241. **11224, a3 ... ````）。同一份权重、同一提示词，切到
`model.eval()` 立刻恢复正常 SQL。原因是训练态下 LoRA/dropout 生效，而 GRPO 需要"干净"的采样
分布。修法：

```python
self.model.eval();  rollouts = sample_group(...);  self.model.train()
```

这条同时保证 \(\pi_{\theta_{\text{old}}}\) 是采样时那一份策略（与反传时同一份权重）。

## 4. 落盘产物（`outputs/runs/<时间戳>_grpo/`）

| 文件 | 内容 |
|---|---|
| `run.json` | 完整解析后配置、规模、启动参数 |
| `train_metrics.jsonl` | 每步：loss、六项奖励均值、advantage 均值/绝对值最大、exec 率、completion 平均长度、截断数、lr、显存峰值、耗时 |
| `completions.jsonl` | 每步每条候选的原始输出（论文 A.2/A.6 的定性分析就靠它） |
| `judge_cache.jsonl` | judge 原始分缓存 |
| `checkpoint-*` / `final/` | LoRA 适配器 + tokenizer + `trainer_state.json` |

实测一步（G=2、128 token）：`loss=-0.0061`、`rewards=[1.0227, 1.0]`、advantage 绝对值最大
0.0114、48 s/步、峰值显存 3.62 GB。

## 5. SFT 基线

`training/sft.py`：completion-only 交叉熵（prompt 掩成 `-100`），复用同一套分块 LM head，
lr 1e-5 + cosine warmup，3 epochs。数据由 `scripts/build_sft_data.py` 生成（prompt = 附录 A.3 的
SFT 提示词，completion = ```sql 围栏里的 gold SQL），gold 跑不通的样本默认跳过并计数。

实测：2 步 6.2 s，loss 0.37 → 0.52（步数太少，只看趋势与可运行性）。

## 6. STaR-SFT 基线

`training/star.py`，四步复刻论文 §3.3：

1. 用附录 A.3 的 **Divide-and-Conquer** 提示词请教师模型产出完整思维链；
2. 抽出最终 SQL 并执行，和 gold 结果一致才保留整条轨迹；
3. 不一致时把 **gold SQL 作为 hint** 追加，重试一次（`star.attempts`）；
4. 通过者写成 SFT 数据。

教师可配置：`teacher: llm`（`.env` 的端点）或 `mock`（离线合成轨迹，**内含 gold SQL，仅用于跑通
管线**，绝不能当成复现结果）。实测 mock 教师 2 例全部保留。

## 7. 表 1 的消融

`scripts/make_ablation_configs.py` 生成 `configs/ablations/*.yaml`（exe / exe+syn /
exe+syn+schema / +ngram / all / only-rlaif / no-reasoning），只改 `rewards.enabled`；配合
`--config configs/ablations/<row>.yaml` 直接跑，命令形如：

```bat
conda run -n rsql python scripts\run_grpo.py --config configs\ablations\exe_syn.yaml ^
    --split dev --limit 2 --steps 2 --group-size 2 --max-new-tokens 128
```
