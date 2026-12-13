# 03 · 六项奖励（论文 §3.2 + 图 2）

奖励是这套方法的核心。下面每一项都给出：论文原话 → 本仓库实现 → 可验证的口径。

| 名称 | 权重 | 值域 | 只在什么情况下计算 |
|---|---|---|---|
| `exec` | 3 | {0,1} | 总是 |
| `judge` | 2 | [0,1] | `exec=0` 时；`exec=1` 直接给 1 |
| `syntax` | 1 | {0,1} | 总是 |
| `schema` | 1 | [0,1] | 总是 |
| `ngram` | 1 | [0,1] | 总是 |
| `format` | 1 | {0,1} | 总是 |

## 1. 执行准确率 `exec`

> "…perform an execution alongside the ground-truth query and compare their resulting outputs"
> `r_exec = 1[exec(o_i) = exec(gold)]`

实现：`rsql/exec_sql.py`

- 只读打开数据库（`file:...?mode=ro&immutable=1`），只允许单条 SELECT/UNION/WITH，写语句与多语句
  在执行前就被拒绝（这也是保护 `D:\JEV\BIRD` 不被改写的手段）。
- 结果比较前做归一：数值 `round(float,6)`；字符串 `strip()`；`NULL` → `("null",)`。
- 默认 **多重集** 比较（`executor.mode=multiset`，即论文的 "exact row match"）；`set` 模式对齐
  BIRD 官方榜单（忽略重复行）。
- 空结果集与空结果集判等（BIRD 口径）。

## 2. LLM 判分 `judge`（RLAIF）

> "This evaluation is performed exclusively for queries with zero execution accuracy"
> 提示词要求输出 `0.0 – 2.0` 的单一数字。

实现：`rsql/rewards/judge_reward.py` + `rsql/llm/judge.py`

- 提示词是附录 A.3 的逐字转录（12 条 rubric），位于 `prompts/templates.py::JUDGE_PROMPT`。
- **缩放**：提示词给 0–2 分、伪代码要求 [0,1]，所以 `r_judge = raw / 2`。图 2 里 1.5 分显示为
  0.75，正是这个换算。
- 三种实现：`OpenAIJudge`（真实调用）、`MockJudge`（离线结构代理）、`CachedJudge`（磁盘缓存 +
  `max_calls` 预算闸门）。预算耗尽时回退到 `MockJudge` 并在 detail 里标 `budget_fallback_mock`。
- 缓存键 `(question, gold_sql, predicted_sql)` 的 sha1，训练重跑不会重复计费。

`MockJudge` 的定义（**不是语言模型**，只为离线冒烟有信号）：

\[
\text{raw}=2\times\big(0.5\cdot J_{\text{ngram}}+0.5\cdot J_{\text{schema}}\big),\ \text{snap to }0.05
\]

单调、有界、与真实 judge 同向，但绝不能被当成 RLAIF 的复现结果。

## 3. 语法 `syntax`

> "a positive score is assigned when the generated SQL query is syntactically valid **and**
> executes without errors, regardless of whether it returns the exact correct result"

实现：`rsql/rewards/syntax_reward.py`。两个条件同时要求：`sqlglot` 按 sqlite 方言解析成功，
**并且** 执行无异常。`rewards.syntax.require_exec=false` 可退化为只查语法。

注意这会让"引用了不存在的列"也拿不到 syntax 分——这是论文原文的口径，不是 bug。

## 4. Schema linking `schema`

> "quantifies the Jaccard similarity between the set of used schema items in the candidate query
> relative to the gold query"

实现：`rsql/linking/items.py` + `rsql/similarity.py`

- 用 `sqlglot` 的 scope 遍历解析别名/子查询，把列解析成 `表.列`；项集合 = **表名 ∪ 限定列名**。
- Jaccard = `|A∩B| / |A∪B|`；两个空集算 1.0。

### 图 2 走查（可复算）

论文图 2 的一对 SQL（只有 SELECT 的列不同）：

```sql
-- gold
SELECT sname FROM satscores WHERE cname='Contra Costa' AND sname is NOT NULL ORDER BY NumTstTakr DESC LIMIT 1
-- gen
SELECT school FROM satscores WHERE cname='Contra Costa' AND sname is NOT NULL ORDER BY NumTstTakr DESC LIMIT 1
```

本实现算出的结果：

| 量 | 论文图 2 | 本实现 | 说明 |
|---|---|---|---|
| schema 项集合（gold） | 4 项 | `{satscores, sname, cname, numtsttakr}` | 一致 |
| schema 项集合（gen） | 4 项 | 多一个 `school`，共 5 项 | 图里 gen 集合没画 `satscores` |
| **schema Jaccard** | **0.6** | **0.8**（4/5） | 见下方说明 |
| **bigram Jaccard** | **0.8** | **0.8**（16/20） | ✅ 完全一致 |

**关于 0.6 vs 0.8**：任何*对称*的"项集合"定义都无法从图里印出来的两条 SQL 得到 0.6——要得到
3/5 的交并比，必须有一条 SQL 的集合缺一个它明明用到的项（gen 的 `AND sname is NOT NULL` 用了
`sname`）。因此本仓库按正文定义（"the set of used schema items"）实现，得 0.8，并在
`tests/test_similarity.py` 里把这个差异写成显式断言与注释。**n-gram 的 0.8 是逐位复现的**，
它反过来唯一确定了分词方式（见下一条）。

## 5. N-gram 相似度 `ngram`

> "computes the Jaccard similarity between n-grams in the candidate and gold SQL queries … using
> bigrams (N=2)"

实现：`rsql/similarity.py::ngram_jaccard`

- `token` 粒度（默认）：正则切出「标识符 / 带引号字符串字面量 / 运算符 / 单字符标点」，小写化，
  相邻二元组取**集合**。
- 这个分词方式是被图 2 的 0.8 唯一确定的：那两条 SQL 各 19 个 token、18 个 bigram，只有 2 个
  bigram 不同 → `16/20 = 0.8`。若把引号字面量再拆开或把 `=` 粘在列名上，会得到 0.79/0.83，都对
  不上论文。
- `unit: char` 提供字符级 ablation（不对应论文）。

## 6. 格式 `format`

> "encourages adherence to a predefined output structure (e.g., using `<reasoning>` and `<answer>` tags)"

实现：`rsql/rewards/format_reward.py` + `rsql/parsing.py`。四项全中才算 1：
`<reasoning>` 非空、`<answer>` 存在、```sql 围栏在 `<answer>` 内部、SQL 非空。

表 1 的 "no reasoning" 变体（`rewards.format.require_reasoning=false`）改成只要求 ```sql 块。

## 7. 权重不变量（论文："no incorrect SQL query can achieve a higher overall reward"）

论文只说"权重是精心选的"，没给证明。本仓库把它变成可执行断言
（`rsql/rewards/composite.py::check_weight_invariant`）：

- 正确 SQL 的下界：必然能解析+执行（syntax=1）、必然是完整结构（format=1），judge 因 exec=1 取 1
  → `3 + 2 + 1 + 1 = 7`
- 错误 SQL 的上界：exec=0，其余全满 → `2 + 1 + 1 + 1 + 1 = 6`
- 故 **7 > 6**，且 `tests/test_rewards.py::test_weight_invariant_holds_for_paper_weights` 锁死。

改任何权重都会被这个断言立刻拦下（`run_grpo.py` 启动时会先打印检查结果）。

这个不变量**只在论文的完整权重组合下成立**。表 1 的 `only-RLAIF` 消融（只开 judge）会不成立：
此时正确与错误同样只能得 2 分（`max_incorrect = min_correct = 2`），因为 exec 被关掉了。
`scripts/make_ablation_configs.py` 生成的全套配置都用 `check_weight_invariant` 跑过一遍，
实测结果：

| 消融 | 不变量 | 上界 / 下界 |
|---|---|---|
| exe | ✅ | 0 / 3 |
| exe+syn | ✅ | 1 / 4 |
| exe+syn+schema | ✅ | 2 / 5 |
| exe+syn+schema+ngram | ✅ | 3 / 6 |
| all | ✅ | 6 / 7 |
| no_reasoning | ✅ | 6 / 7 |
| **only_rlaif** | ❌ | 2 / 2 |

也就是说 `only_rlaif` 只能作为诊断行，不能当成"可优化的奖励"来训练——这正好解释了论文为什么把
它单独列一行而不是当作候选方案。
