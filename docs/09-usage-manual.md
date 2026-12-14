# 从两题验证到正式对照实验

先完成[服务器准备](07-environment.md)。下列命令在 Linux 项目根目录执行，用 2 号卡举例。所有输出目录应保持独立。

## 运行范围

| 参数 | 常规入口处理范围 |
|---|---|
| 无 | 全部符合筛选条件的记录 |
| `--dry-run` | 按配置 `run.limit` 试跑，基础配置为 5 条 |
| `--limit 20` | 前 20 条 |
| `--dry-run --limit 20` | 前 20 条，试跑最多 200 条 |

试跑会实际执行训练、推理或评测，可能写文件和调用 API。试跑请使用独立输出路径。训练步数、API 预算等限制独立生效。推理和评测分别指定范围。

## 1. 无 API 的快速检查

```bash
conda run -n rsql python scripts/compare.py --gpu 2 --limit 2
```

脚本创建独立目录，训练两题后在 dev 上分别评测基座与适配器。加 `--mock` 仅检查数据、预测和报告。已有适配器时传 `--adapter outputs/grpo01/final` 跳过训练。`--limit` 在这个脚本中控制 dev 题数，不传时默认整个 dev，显式指定时范围为 1 到 200。`--dry-run` 默认取 2 题。

## 2. 准备正式训练数据

以下全量命令仅供远端使用。先确认数据库挂载与 API 预算。双评审对 9,428 道题需要 18,856 次逻辑请求，重试另计。在项目根目录的 `.env` 中分别配置两位评审，变量名见 `.env.example`。

| 评审 | API 地址 | 密钥 | 模型名 |
|---|---|---|---|
| 1 | `FILTER_1_API_BASE` | `FILTER_1_API_KEY` | `FILTER_1_API_MODEL` |
| 2 | `FILTER_2_API_BASE` | `FILTER_2_API_KEY` | `FILTER_2_API_MODEL` |

两套配置都要填完整，地址应为兼容 OpenAI 的 API 根路径（例如以 `/v1` 结尾）。可以使用相同的服务和模型，仍会分别请求两次。只有两次均判错才剔除样本。同一模型在零温度下可能给出完全相同的判断。筛选不会借用训练奖励和链接阶段的 `OPENAI_API_*` 配置。

```bash
conda run -n rsql python scripts/build_schema.py --split train
conda run -n rsql python scripts/build_schema.py --split dev
conda run -n rsql python scripts/filter_train.py --split train --limit 2 --max-calls 4 --out artifacts/pilot.jsonl
conda run -n rsql python scripts/filter_train.py --split train --max-calls 18856 --out artifacts/reviews.jsonl
```

筛选文件采用独占创建。服务失败时检查已写记录，新任务换输出文件。训练会检查全体题号、数据库和两份判定，再筛选保留题目。不要把试跑文件用于正式训练，也不要用前 8,026 题代替筛选。

## 3. 训练

```bash
conda run -n rsql python scripts/run_grpo.py --gpu 2 --split train --config configs/grpo_3b_full.yaml --train-filter artifacts/reviews.jsonl --limit 2 --steps 1 --set grpo.grad_accum=2 --out outputs/pilot01
conda run -n rsql python scripts/run_grpo.py --gpu 2 --split train --config configs/grpo_3b_full.yaml --train-filter artifacts/reviews.jsonl --out outputs/grpo01
```

先检查短训练的候选和优势，再启动第二条。正式配置还会调用链接器和评审。按 8,026 题、3 轮、每题 6 个候选计算，最多有 144,468 个候选需要判分。执行正确或缓存命中会减少调用。默认评审无调用上限，设置上限后超额会回退到 mock，需记录这一差异。

## 4. 同条件评测

```bash
conda run -n rsql python scripts/run_inference.py --gpu 2 --split dev --link-mode llm --no-rewards --out outputs/base01
conda run -n rsql python scripts/run_inference.py --gpu 2 --split dev --link-mode llm --no-rewards --adapter outputs/grpo01/final --out outputs/tuned01
conda run -n rsql python scripts/evaluate.py --split dev --records outputs/base01/predictions.jsonl
conda run -n rsql python scripts/evaluate.py --split dev --records outputs/tuned01/predictions.jsonl
```

如果有第二张空闲卡，可在训练期间用另一张卡运行基座推理。适配器评测需等训练保存完成。比较两份报告前核对实际题数和链接模式，尤其注意 API 失败时的回退。
