# 01 · 架构

一句话：**一条离线数据链 + 三个可复用组件（链接器 / 奖励器 / 评测器）+ 三条训练/推理入口**。
所有"论文里说过"的东西都在同一个 Python 包里，脚本只做参数解析和编排。

## 分层

```
                    configs/*.yaml（论文超参的唯一来源）
                              │
  ┌───────────────────────────┴───────────────────────────┐
  │                       rsql/                            │
  │                                                        │
  │  data/            schema 画像：BIRD tables.json         │
  │   bird.py         + database_description/*.csv         │
  │   schema_build.py + sqlite 取样值                      │
  │   ddl.py          → 论文风格 CREATE TABLE              │
  │                                                        │
  │  linking/         items.py   AST → schema 项集合        │
  │   gold.py         启发式 / LLM / gold / union           │
  │   heuristic.py    cache.py（按 split+mode+model 落盘）  │
  │   llm.py  link.py                                      │
  │                                                        │
  │  prompts/         附录 A.3 全部提示词的逐字转录          │
  │  parsing.py       <reasoning>/<answer> 解析            │
  │                                                        │
  │  exec_sql.py      只读执行 + 值归一 + 多重集比较         │
  │  similarity.py    词级 n-gram Jaccard / schema Jaccard  │
  │                                                        │
  │  rewards/         六个奖励各一文件 + composite.py       │
  │  llm/             OpenAI 兼容客户端 + judge 三实现      │
  │                                                        │
  │  training/        modeling  loss  rollout  grpo  sft    │
  │  inference/       generator  selector  pipeline         │
  │  evaluation/      ex  metrics  report                   │
  └────────────────────────────────────────────────────────┘
                              │
        artifacts/（可重建）           outputs/runs/<时间戳>/（一次运行全留痕）
```

## 三处"只允许一个真相"的设计

1. **EX 只有一份实现**：训练奖励里的 `exec_reward` 和评测里的 `ex.py` 都调用
   `exec_sql.results_equal`，所以"训练时认为对了"和"报告里算对了"不可能出现偏差。
2. **schema 项集合只有一份定义**：`linking/items.py`，奖励 4 和评测的 schema Jaccard 共用。
3. **提示词只有一份**：`prompts/templates.py`，训练、推理、judge、STaR 全部从它渲染；改一处
   就会同时影响全部入口（这也是为什么改它必须同步 `docs/02` 与 `docs/03`）。

## 数据流（训练一步）

```
BIRD record(qid, question, evidence, gold SQL, db_id)
   │  schema artefact（表/列/类型/主键/外键/样例值/列描述）
   ▼
linking（训练默认 union = 链接结果 ∪ gold 用到的表）
   ▼
DDL → GRPO 提示词（附录 A.3）→ chat template → token ids
   ▼
采样 G 个 completion ──► 解析 <reasoning>/<answer>
   │
   ├─ r_exec   （只读执行 + 多重集等值）
   ├─ r_judge  （仅 r_exec=0 时调用，原始 0–2 分 ÷2）
   ├─ r_syntax ├─ r_schema ├─ r_ngram ├─ r_format
   ▼
r_i = Σ w_f r_f ；A_i = r_i − mean(r)
   ▼
逐 completion 反传（显存与 G 解耦）：clip 目标 + k3 KL(πθ‖πref)
   ▼
AdamW 更新 → 落 train_metrics.jsonl（六项均分、advantage、长度、显存）
```

## 为什么不用 TRL

- 论文的 `A_i = r_i − mean(r)` **不除标准差**，且每个采样组只做一次更新；这需要能改到
  advantage 与 loss 归一化，用自写实现更直接。
- `G=6` 的 sample+backward 在 5GB 里必须按 completion 微批、并且把 LM head 分块做
  `log_softmax`（词表 151,936）。这是内存问题，不是框架能一键开关的选项。
- 依赖越少越可复现：最终运行依赖只有 torch / transformers / peft / bitsandbytes / sqlglot。

## 模块边界约定

| 约定 | 含义 |
|---|---|
| `gold` 只出现在 LLM-free 路径 | 推理期 schema 只能来自 `llm`/`heuristic`；`gold` 供 FS-EX 与训练期 union |
| 奖励层不写盘、不改模型 | 除 judge 缓存外纯计算，便于单测 |
| 入口脚本不写业务逻辑 | `scripts/*.py` 只解析参数、建 run 目录、调用包 |
| 每个 run 一份 `run.json` | 含完整解析后配置 + 代码版本 + 规模，报告里的任何数字都能回溯 |
