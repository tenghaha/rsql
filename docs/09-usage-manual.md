# 从限量调试到正式对照实验

以下命令使用 Bash，在同一个终端按顺序执行。首次部署先看[环境准备](07-environment.md)。**第 1 至 4 节仅跑少量样本。第 5 节是独立的全量流程。**

## 1. 选择设备和输出目录

先确认物理卡空闲或允许共享，再替换 GPU 编号。每次新实验重新执行本节，记下打印的目录。后续步骤依赖这里的变量。

```bash
cd /home/teng/rsql
export PATH="$HOME/miniconda3/bin:$PATH"
export BIRD_ROOT="$PWD/data/BIRD"
export MODEL_PATH="$PWD/models/Qwen2.5-Coder-3B-Instruct"
nvidia-smi
GPU=3
RUN=$(conda run -n rsql python -c "from pathlib import Path; import tempfile; Path('outputs').mkdir(exist_ok=True); print(tempfile.mkdtemp(prefix='pilot-', dir='outputs'))")
echo "$RUN"
ART="paths.artifacts=$RUN/artifacts"
```

可选的无 API 检查为 `conda run -n rsql python scripts/compare.py --gpu "$GPU" --limit 2`。它会单独训练两步，再在两道 dev 题上比较基座与适配器。加 `--mock` 仅检查数据、预测和报告。这个入口的 `--limit` 只控制 dev 题数，显式范围为 1 到 200，`--dry-run` 默认取 2 题。

常规入口默认处理所有符合条件的记录。`--dry-run` 按配置 `run.limit` 试跑，基础配置为 5 条，试跑最多 200 条。`--limit N` 优先指定数量。试跑也会写文件和调用 API。推理和评测需要分别传入范围。

## 2. 双评审筛选与链接

在项目根目录的私有 `.env` 中填好三组变量。API 地址使用兼容 OpenAI 的根路径，客户端自动追加 `/chat/completions`。

| 用途 | API 地址 | 密钥 | 模型 |
|---|---|---|---|
| 筛选 1 | FILTER_1_API_BASE | FILTER_1_API_KEY | FILTER_1_API_MODEL |
| 筛选 2 | FILTER_2_API_BASE | FILTER_2_API_KEY | FILTER_2_API_MODEL |
| 链接、奖励 | OPENAI_API_BASE | OPENAI_API_KEY | OPENAI_API_MODEL |

两位筛选评审可以使用同一模型，仍会分别请求。只有两次都判错才剔除。筛选会发送问题、提示、DDL 和参考 SQL。链接只发送问题、提示和候选 DDL。奖励评审还会收到参考 SQL 与候选 SQL。

```bash
conda run -n rsql python scripts/build_schema.py --split train --limit 2 --set "$ART"
conda run -n rsql python scripts/build_schema.py --split dev --limit 2 --set "$ART"
conda run -n rsql python scripts/filter_train.py --split train --limit 2 --max-calls 4 --out "$RUN/pilot.jsonl" --set "$ART"
conda run -n rsql python scripts/build_links.py --split dev --mode llm --limit 2 --set "$ART"
conda run -n rsql python scripts/build_links.py --split train --mode union --limit 2 --train-filter "$RUN/pilot.jsonl" --set "$ART"
```

检查筛选日志中的 kept。若两题都被剔除，请暂停并核对评审结果。筛选、训练链接和训练用相同的前 N 题清单，`--limit 2` 表示审核原始前两题，实际训练题数可能更少。部分清单不能配合偏移、指定数据库或难度筛选。使用完整清单时先筛选再取 N 条保留记录。

## 3. 用真实奖励训练一步

```bash
conda run -n rsql python scripts/run_grpo.py --gpu "$GPU" --split train --config configs/grpo_3b_full.yaml --train-filter "$RUN/pilot.jsonl" --limit 2 --steps 1 --group-size 2 --set grpo.grad_accum=1 --set model.max_prompt_tokens=4608 --out "$RUN/train" --set "$ART"
```

本步骤只更新一次，每组两个候选。检查 `$RUN/train/train_metrics.jsonl` 中的奖励、优势和截断数，并确认存在 `$RUN/train/final/adapter_model.safetensors`。执行正确的候选跳过 API 判分，全部正确时可能不生成评审缓存。

## 4. 同一道 dev 题对照

```bash
conda run -n rsql python scripts/run_inference.py --gpu "$GPU" --split dev --link-mode llm --limit 1 --no-rewards --out "$RUN/base" --set "$ART"
conda run -n rsql python scripts/evaluate.py --split dev --limit 1 --records "$RUN/base/predictions.jsonl" --set "$ART"
conda run -n rsql python scripts/run_inference.py --gpu "$GPU" --split dev --link-mode llm --limit 1 --no-rewards --out "$RUN/tuned" --adapter "$RUN/train/final" --set "$ART"
conda run -n rsql python scripts/evaluate.py --split dev --limit 1 --records "$RUN/tuned/predictions.jsonl" --set "$ART"
```

对比 `$RUN/base/report.md` 和 `$RUN/tuned/report.md`。核对 qid、输入和链接模式后再比较 EX。单题仅验证流程。

## 5. 全量实验（单独启动）

**以下命令无数量限制，本次未执行。** 需先完成第 1 节并确认费用与 GPU 配额。筛选 9,428 题需要 18,856 次逻辑请求，网络重试另计。若保留 8,026 题，三轮、每题六个候选共 144,468 个候选，实际调用受执行正确率和缓存影响。正式配置默认不限制奖励评审次数。

```bash
FULL=$(conda run -n rsql python -c "import tempfile; print(tempfile.mkdtemp(prefix='full-', dir='outputs'))")
DATA="paths.artifacts=$FULL/artifacts"
conda run -n rsql python scripts/build_schema.py --split train --set "$DATA"
conda run -n rsql python scripts/build_schema.py --split dev --set "$DATA"
conda run -n rsql python scripts/filter_train.py --split train --max-calls 18856 --out "$FULL/reviews.jsonl" --set "$DATA"
conda run -n rsql python scripts/run_grpo.py --gpu "$GPU" --split train --config configs/grpo_3b_full.yaml --train-filter "$FULL/reviews.jsonl" --out "$FULL/train" --set "$DATA"
conda run -n rsql python scripts/run_inference.py --gpu "$GPU" --split dev --link-mode llm --no-rewards --out "$FULL/base" --set "$DATA"
conda run -n rsql python scripts/run_inference.py --gpu "$GPU" --split dev --link-mode llm --no-rewards --adapter "$FULL/train/final" --out "$FULL/tuned" --set "$DATA"
conda run -n rsql python scripts/evaluate.py --split dev --records "$FULL/base/predictions.jsonl" --set "$DATA"
conda run -n rsql python scripts/evaluate.py --split dev --records "$FULL/tuned/predictions.jsonl" --set "$DATA"
```

## 中断后续跑筛选

确认上一个进程已退出，`FULL` 指向原目录。重新登录后需恢复第 1 节的 PATH、BIRD_ROOT 和 MODEL_PATH，手动将 FULL 设置为原实验目录，不要重新生成 FULL。保持相同数据、排序、评审和筛选条件。

先核对已有记录。下面假设已完成 20 条，`--max-calls 0` 禁止新增逻辑评审。

```bash
DATA="paths.artifacts=$FULL/artifacts"
conda run --no-capture-output -n rsql python -u scripts/filter_train.py --split train --resume --limit 20 --max-calls 0 --out "$FULL/reviews.jsonl" --set "$DATA"
```

`--limit N` 指包含已有记录在内的目标总题数。仅补下一题时，改为 `--limit 21 --max-calls 2`。脚本校验原清单与所选题目的顺序、题号、数据库和两份判定。若尾行损坏、重复或错位，脚本停止，不会覆盖文件。首题失败且未创建文件时去掉 `--resume`。

如决定恢复**全部剩余题目**，去掉限量，使用以下命令。日志追加写入，避免覆盖旧记录。

```bash
conda run --no-capture-output -n rsql python -u scripts/filter_train.py --split train --resume --max-calls 18856 --out "$FULL/reviews.jsonl" --set "$DATA" --set llm.max_tokens=4096 >> "$FULL/filter_train.log" 2>&1
```

`--max-calls` 是本次新增的逻辑评审预算，默认 100，每道未完成题需要 2 次。每位评审首次请求失败后最多重试两次，网络失败、截断和无效 JSON 共用这两次重试。重试会产生额外请求。任一评审连续三次失败后，脚本记录该题并继续下一题。若进程中途退出，尚未落盘的题会重新评审。使用 `--no-capture-output` 和 `python -u` 可实时查看日志，避免错误信息出现在较早的进度行前面。

### 如何核对跳过的题目

清单中的 `status: skipped` 表示生成失败，`failed_reviewer`、`reason` 分别说明失败的评审编号和原因。该行只保留已完成的判定，`keep` 固定为 false。续跑会跳过已记录的失败题，训练也会排除它们。旧版双评审清单仍可使用。

日志分别汇总保留（kept）、双判错（dropped）和生成失败（skipped）。如果连续出现大量 request_failed，请检查 API 额度、网络和密钥，避免继续消耗预算。

## 故障排查

| 现象 | 处理 |
|---|---|
| 找不到 conda 或数据 | 回到第 1 节，检查路径和当前终端的环境变量 |
| 筛选文件已存在 | 继续原任务加 `--resume`，独立实验换目录。不要同时运行两个筛选进程 |
| 评审截断 | 默认 2,048 tokens，截断或 JSON 无效时仅重试当前评审，依次尝试 4,096 和 8,192。仍失败则跳过该题，继续下一题 |
| 链接或奖励报错 | 检查服务地址、余额、模型名和输出预算。DeepSeek 官方接口的 deepseek-flash 默认关闭思考以保留短答案预算 |
| 清单覆盖不匹配 | 检查题号、数据库和两份判定。试跑要使用相同的 N，正式训练必须提供完整清单 |
| 预测题数翻倍 | JSONL 采用追加写入。每次运行使用新目录，不复用旧的 base 或 tuned |
