# 02 · 方法（论文 Algorithm 1 的落地）

目标：把 *Reasoning-SQL* 的训练目标与奖励集合，变成一段能在这台 8GB 显卡上跑、且每一步都能
对应回论文的代码。

## 1. 形式化

单个问题 \(q\) 与（过滤后的）schema \(S\)，策略 \(\pi_\theta\) 采样 \(G\) 个候选
\(o_1..o_G\)。每个候选的复合奖励

\[
r_i=\sum_{f} w_f \, r_f(o_i),\quad f\in\{\text{exec},\text{judge},\text{syntax},\text{schema},\text{ngram},\text{format}\}
\]

组内相对优势（论文伪代码只做中心化，**不除标准差**）：

\[
A_i=r_i-\frac1G\sum_{j=1}^{G}r_j
\]

目标函数（论文 Eq. 1）：

\[
J_{\text{GRPO}}(\theta)=\mathbb{E}\Big[\frac1G\sum_i \min\big(\rho_i A_i,\ \mathrm{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i\big)\Big]-\beta\,D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})
\]

其中 \(\rho_i=\pi_\theta(o_i\mid q,S)/\pi_{\theta_{\text{old}}}(o_i\mid q,S)\)。实现里：

- \(\rho\) **按 token** 算再按 token 求和（DeepSeekMath/GRPO 的常规做法）；论文 Eq. 1 写的是序列级
  概率，两者只差一个归一化常数，方向一致。
- \(\epsilon=0.2\)、\(\beta=0.04\) 是论文**未披露**的值，取 GRPO 社区默认（见下表）。
- \(D_{\mathrm{KL}}\) 用 k3 无偏估计：\(r=\pi_\theta/\pi_{\text{ref}}\)，\(\hat D_{\mathrm{KL}}=(r-1)-\log r\ge 0\)。
- \(\pi_{\text{ref}}\) = **同一份权重关掉 LoRA 适配器**，不额外占显存。

## 2. 一步训练的时序（`rsql/training/grpo.py`）

```
for example in batch:
    model.eval()                 # 关键：生成时关掉 dropout
    rollouts = sample_group(..., G)        # 只取 token ids，不保存 logits
    model.train()
    rewards  = evaluator.evaluate_group(ctx, [r.text])   # 六项奖励
    A        = r - mean(r)
    for each rollout:                       # 逐个反传，显存与 G 解耦
        logp     = completion_logprobs(model, ...)        # 有梯度
        old_logp = logp.detach()                          # = 采样时的策略（见下）
        ref_logp = completion_logprobs(model.disable_adapter(), ...)  # 无梯度
        loss    += [ -min(ρA, clip(ρ)A) + β·KL_k3 ] / Σtokens
        loss.backward()
    optimizer.step(); scheduler.step()      # AdamW, lr=1e-6 常数 + 0.1% warmup
```

**为什么 `old_logp = logp.detach()` 是对的**：每一步采样完立刻只做一次更新，所以反传前
\(\pi_\theta\) 与采样时的 \(\pi_{\theta_{\text{old}}}\) 是同一份权重，\(\rho\equiv1\)。此时
`min(ρA, clip)A` 的梯度退化成 REINFORCE 的 \(A\nabla\log\pi\)，与 TRL/DeepSeekMath 在
`num_iterations=1` 下的行为完全一致。配置项 `grpo.reuse_old_logps`（默认 true）可关掉它，
改为额外做一次 no_grad 前向来取旧的 log-prob（`num_iterations>1` 时必须关）。

**为什么按 completion 微批**：见 `docs/05-training.md` 的显存预算表。把 G 条候选放在一个
batch 里，激活值随 G 线性增长；逐条反传后峰值只与单条长度有关。

## 3. 论文元素对照

| 论文位置 | 论文内容 | 本仓库 | 一致? |
|---|---|---|---|
| A.7 候选数 | \(G\) 个 | `grpo.group_size`（默认 6，冒烟 2） | ✅ |
| A.7 exec | \(1[\mathrm{exec}(o_i)=\mathrm{exec}(gold)]\) | `rewards/exec_reward.py` | ✅ |
| A.7 judge | 仅 exec=0 时调用，\([0,1]\) | `rewards/judge_reward.py`（原始 0–2 分 ÷2） | ✅ |
| A.7 syntax | 语法有效且能执行 | `rewards/syntax_reward.py` | ✅ |
| A.7 schema | 集合 Jaccard | `rewards/schema_reward.py` | ✅ |
| A.7 ngram | n-gram Jaccard（N=2） | `rewards/ngram_reward.py` | ✅ |
| A.7 format | 结构奖励 | `rewards/format_reward.py` | ✅ |
| A.7 优势 | \(r_i-\mathrm{mean}\) | `composite.advantages(scale="mean")` | ✅ |
| A.7 加权和 | \(w_{\text{exec}}{=}3,w_{\text{judge}}{=}2\)，其余 1 | `configs/base.yaml` | ✅ |
| A.1 超参 | lr 1e-6 常数 + 0.1% warmup，有效 batch 32，3 epochs，G=6 | `grpo.*`；冒烟改小 | 值一致，规模受限 |
| §4.1 训练集 | 8,026（9,428 去噪） | `scripts/filter_train.py`（同形，默认全量） | 偏差 |
| §4.1 schema linking | Gemini-1.5-Pro（CHESS） | `linking/`：llm / heuristic / gold / union | 可替换 |
| §3.3 SFT | lr 1e-5 cosine，3 epochs | `training/sft.py` | ✅ |
| §3.3 STaR-SFT | D&C 提示词 + 强模型轨迹 | `training/star.py` | 教师可换 |

## 4. 论文未披露、由本实现补默认值的项

| 项 | 取值 | 依据 |
|---|---|---|
| clip \(\epsilon\) | 0.2 | PPO/GRPO 惯例 |
| KL 系数 \(\beta\) | 0.04 | TRL 默认 |
| 采样温度 / top-p（训练） | 1.0 / 1.0 | GRPO 惯例（采样需多样性） |
| 采样温度（推理） | 0.0 贪心；Pass@K 用 0.5 | 论文 A.4 |
| 损失归一化 | 组内总 token 数 | DeepSeekMath |
| 权重衰减 / max_grad_norm | 0.0 / 1.0 | 常规 |
| 初始化 | Qwen2.5-Coder-3B-**Instruct** | 论文表 1 的 base 是 instruct 模型 |

## 5. 与论文的实质差异（必须知道）

1. **没有 8×H100**：全量训练不可行，本机只验证"一步训练在数学与工程上都跑得通"。
2. **schema linking 不是 Gemini**：论文的过滤 schema 来自 Gemini-1.5-Pro + 与 gold schema 求并；
   我们默认启发式链接器（离线），可切任意 OpenAI 兼容模型。链接质量直接决定 EX 上限。
3. **judge 默认是结构代理**：`mock` 用 schema/ngram 相似度模拟 0–2 分的单调代理，只为让离线
   冒烟有信号；正式实验应设 `rewards.judge.provider=openai`。
4. **训练集未去噪**：默认用全量 9,428 条；去噪脚本同形实现，但全量调用需要 API 预算。

这四条都写进了 `docs/08-reproduction-status.md` 的偏差表，并在报告里显式标注。
