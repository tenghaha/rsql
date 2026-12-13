# 06 · 推理与评测

## 1. 推理流水线（`rsql/inference/`）

```
问题 + hint
   │
   ├─ schema linking（llm / heuristic；gold 被禁止）
   ▼
DDL（论文 CREATE TABLE 风格）→ 提示词（grpo / sft / star / no_reasoning 四选一）
   ▼
chat template → 生成 n 个候选（hf 本地 / openai / mock 三种后端）
   ▼
解析 <reasoning>/<answer> → 可选自纠（执行报错回灌，1 轮）
   ▼
选择（first / exec_first / exec_vote）→ predictions.jsonl + prompts.jsonl + run.json
```

**选择策略只用无 gold 的信号**：`exec_vote` 是执行结果自一致性投票。论文用 CHASE-SQL 训练出的
14B 二分类 verifier；本机训不了，接口留在 `selector.py`，并明确说明 judge-based 选择会泄漏 gold，
因此不提供。

**自纠**（`inference.self_correct`）是本仓库的 CHASE-SQL 风格补充，提示词在
`prompts/templates.py::CORRECTION_PROMPT`（标注 `[ours]`），只把执行错误回灌，不含 gold。

## 2. 三种推理后端

| 后端 | 用途 | 是否需要 GPU/网络 |
|---|---|---|
| `hf` | 本地 4bit 3B（可挂 LoRA 适配器） | GPU |
| `openai` | `.env` 指向的模型（用于对照/无 GPU 验证链路） | 网络 |
| `mock` | 从 prompt 里第一张表生成确定性 SQL | 都不需要 |

`mock` 只用来验证"解析→执行→奖励→选择→评测→报告"这条链，报告头部会强制标注
`推理后端：mock（只验证管线，不代表模型能力）`。

## 3. EX 口径（`rsql/evaluation/ex.py`）

- 预测与 gold 都只读执行，比较归一后的行（数值 6 位小数、字符串 strip、列名忽略、行序无关）。
- `executor.mode=multiset`（默认）= 论文的 exact row match；`set` = BIRD 官方榜单口径。
- gold 本身执行失败的样本会被计数（`gold 无法执行`），不会静默算成 0。
- FS-EX（filtered-schema EX）= 用 `--link-mode gold` 再跑一次：此时 prompt 里的 schema 就是 gold
  用到的表，对应论文表 2 的第二列。

## 4. 报告（`scripts/evaluate.py` → `report.md` + `eval_details.json`）

报告包含：总体（EX / 可执行率 / 语法 / 格式 / Schema Jaccard / N-gram Jaccard）、BIRD 难度分层
（表 6 的口径）、分库表、与论文表 2 的静态参照、失败样例（预测 vs gold + 错因线索）。

实测（mock 后端，MINIDEV 5 题）：EX 0.00、可执行率 100%、Schema Jaccard 21.43%、N-gram 0.69%
——符合"SQL 能跑但与问题无关"的预期，说明指标链路正确。

## 5. 3B 真实推理（冒烟记录）

| 项 | 值 |
|---|---|
| 模型 | Qwen2.5-Coder-3B-Instruct，4bit NF4 |
| 题 | MINIDEV qid 1471（debit_card_specializing） |
| 预算 | 512 new tokens，贪心 |
| 结果 | 完整 `<reasoning>`+`<answer>`，SQL 可执行且与 gold 结果一致（exec=1、format=1） |
| 耗时 | 90.9 s（约 5.6 token/s，Windows + 4bit + 无 flash-attn） |
| 峰值显存 | ~3.0 GB |

把 GRPO 训了 1 步的 LoRA 适配器挂回去再推理，同样得到可执行结果（153 s/题），验证了
"训练 → 保存 → 加载 → 推理"的闭环。

## 6. 已知限制

- 3B 的思维链长度常见 300–500 token；`max_new_tokens < 256` 时经常在 `<answer>` 之前被截断，
  于是 `format_ok=false`、`pred_sql` 为空。这不是解析 bug，报告里会把截断计入。
- 启发式 linking 偏宽（实测 dev 前 5 题选 3 表），会拉长 prompt、稀释注意力；论文用 Gemini 过滤
  后 schema 更紧。
- BIRD 官方评测器有自己的一套归一（例如数值比较与列顺序）；本实现给出 `multiset`/`set` 两档，
  与官方分数可能有小差异，报告里注明了口径。
