# Reasoning-SQL 复现

本项目在 BIRD 上检验一个问题：用执行结果和五项辅助奖励训练后，模型能否在相同问题和数据库上答对更多题？

当前实现以 [Reasoning-SQL v2](https://arxiv.org/abs/2503.23157v2) 的 Algorithm 1 为依据，使用 Qwen2.5-Coder-3B-Instruct、BF16 和 LoRA。**尚未复现论文表 2 的分数**。训练数据、链接器和更新方式的差异见[论文核对记录](docs/08-reproduction-status.md)。

## 在 A100 上开始

**默认处理全部符合条件的记录。** 用 `--dry-run` 进行小样本实跑，仍会写文件，配置 API 时可能产生费用。`--limit N` 优先指定数量。

先按[环境准备](docs/07-environment.md)配置 Linux、CUDA、BIRD 和模型路径。以下命令用于当前服务器，示例选择物理卡 3。真实 API 筛选、链接与单步训练见[操作手册](docs/09-usage-manual.md)。

```bash
cd /home/teng/rsql
export PATH="$HOME/miniconda3/bin:$PATH"
nvidia-smi
conda run -n rsql python scripts/compare.py --gpu 3 --limit 2
```

脚本在 train 上做两步短训练，然后让基座和适配器分别回答相同的 dev 题目。对比 `outputs/compare-*/base/report.md` 和同目录下的 `lora/report.md`。两题只能验证流程，正式实验请按[操作手册](docs/09-usage-manual.md)准备筛选数据与独立评测。

## 阅读顺序

| 想了解的问题 | 文档 |
|---|---|
| 数据从哪里进入训练和评测？ | [架构](docs/01-architecture.md) · [数据与链接](docs/04-data-schema.md) |
| 一个候选如何影响梯度？ | [目标函数](docs/02-method.md) · [六项奖励](docs/03-rewards.md) |
| 如何判断训练是否有效？ | [训练日志](docs/05-training.md) · [推理与评测](docs/06-inference-eval.md) |
