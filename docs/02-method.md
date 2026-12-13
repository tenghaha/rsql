# GRPO 如何使用一组 SQL 候选

给定问题、提示和链接后的数据库结构，当前策略一次采样 $G$ 个回答。对每个回答计算[六项奖励](03-rewards.md)，然后减去本组均值。

$$
A_i=r_i-\frac1G\sum_{j=1}^G r_j
$$

例如两个候选分别得 7 分和 5 分，优势就是 +1 和 −1。所有回答同分时，策略奖励项不产生梯度，KL 项仍可能产生梯度。附录 A.7 没有除以组内标准差。

## 论文目标与实现

式 (1) 使用候选概率比 $\rho_i=\pi_\theta(o_i|q,S)/\pi_{old}(o_i|q,S)$，最大化

$$
\frac1G\sum_i\min\{\rho_i A_i,\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i\}
-\beta D_{KL}(\pi_\theta\Vert\pi_{ref}).
$$

代码在回答 token 上计算概率比和裁剪项，先对每条回答的有效 token 取平均，再对非空回答等权平均。这个近似与整条序列概率比有区别。`group_tokens` 则把整组 token 一起平均，长答案占比更大。

- 每组只更新一次。旧策略取当前对数概率的停止梯度副本，初始比值为 1，裁剪通常不会生效。多次复用同一组样本需要另存旧策略概率。
- 禁用 LoRA 得到冻结的参考策略。令 $d=\log\pi_{ref}-\log\pi_\theta$，使用 $e^d-d-1$ 估计 KL。概率相同时该项为零。
- 论文没有给出这里使用的全部实现细节。裁剪阈值 0.2、KL 系数 0.04、采样温度 1 和 LoRA 秩 16 均为项目选择。

公式对应 `rsql/training/loss.py`，候选加权与更新对应 `rsql/training/grpo.py`。检查梯度请看 `tests/test_grpo_math.py` 和 `tests/test_server.py`。
