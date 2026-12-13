# 从两题验证到正式对照实验

先完成[服务器准备](07-environment.md)。下列命令在 Linux 项目根目录执行，用 2 号卡举例。所有输出目录应保持独立。

## 1. 无 API 的快速检查

```bash
conda run -n rsql python scripts/compare.py --gpu 2 --limit 2
```

脚本创建独立目录，训练两题后在 dev 上分别评测基座与适配器。加 `--mock` 仅检查数据、预测和报告。已有适配器时传 `--adapter outputs/grpo01/final` 跳过训练。`--limit` 在这个脚本中控制 dev 题数，最多 200。

## 2. 准备正式训练数据

以下全量命令仅供远端使用。先确认数据库挂载与 API 预算。双评审对 9,428 道题需要 18,856 次逻辑请求，重试另计。两种模型必须可从同一服务访问。以下模型名仅作示例。

```bash
conda run -n rsql python scripts/build_schema.py --split train --allow-full
conda run -n rsql python scripts/build_schema.py --split dev --allow-full
conda run -n rsql python scripts/filter_train.py --split train --models gemini-2.0-flash,gpt-4o --limit 2 --max-calls 4 --out artifacts/pilot.jsonl
conda run -n rsql python scripts/filter_train.py --split train --models gemini-2.0-flash,gpt-4o --allow-full --max-calls 18856 --out artifacts/reviews.jsonl
```

筛选文件采用独占创建。服务失败时检查已写记录，新任务换输出文件。训练会检查全体题号、数据库和两份判定，再筛选保留题目。不要把试跑文件用于正式训练，也不要用前 8,026 题代替筛选。

## 3. 训练

```bash
conda run -n rsql python scripts/run_grpo.py --gpu 2 --split train --config configs/grpo_3b_full.yaml --train-filter artifacts/reviews.jsonl --limit 2 --steps 1 --set grpo.grad_accum=2 --out outputs/pilot01
conda run -n rsql python scripts/run_grpo.py --gpu 2 --split train --config configs/grpo_3b_full.yaml --train-filter artifacts/reviews.jsonl --allow-full --out outputs/grpo01
```

先检查短训练的候选和优势，再启动第二条。正式配置还会调用链接器和评审。按 8,026 题、3 轮、每题 6 个候选计算，最多有 144,468 个候选需要判分。执行正确或缓存命中会减少调用。默认评审无调用上限，设置上限后超额会回退到 mock，需记录这一差异。

## 4. 同条件评测

```bash
conda run -n rsql python scripts/run_inference.py --gpu 2 --split dev --link-mode llm --no-rewards --allow-full --out outputs/base01
conda run -n rsql python scripts/run_inference.py --gpu 2 --split dev --link-mode llm --no-rewards --allow-full --adapter outputs/grpo01/final --out outputs/tuned01
conda run -n rsql python scripts/evaluate.py --split dev --allow-full --records outputs/base01/predictions.jsonl
conda run -n rsql python scripts/evaluate.py --split dev --allow-full --records outputs/tuned01/predictions.jsonl
```

如果有第二张空闲卡，可在训练期间用另一张卡运行基座推理。适配器评测需等训练保存完成。比较两份报告前核对实际题数和链接模式，尤其注意 API 失败时的回退。

常规入口未指定数量时默认 5 题，实验配置可缩小范围。`--allow-full` 且不传 `--limit` 才会解除默认数量限制。只想先检查 20 题时，推理和评测都传 `--limit 20`。
