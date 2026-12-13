# 04 · 数据与 schema

## 1. 用到的 BIRD 分片（只读，路径来自 `D:\JEV\BIRD`）

| split | 文件 | 规模 | 用途 |
|---|---|---|---|
| `dev` | `dev_20240627/dev.json` | 1534 题（simple 925 / moderate 464 / challenging 145） | 冒烟与评测 |
| `minidev` | `MINIDEV/mini_dev_sqlite.json` | 500 题 | 冒烟与快速评测 |
| `train` | `train/train.json` | 9428 题 / 69 库 | 训练（论文去噪后 8026） |

字段：`question_id / db_id / question / evidence(=hint) / SQL(=gold) / difficulty`（train 无 difficulty）。
数据库为 `databases/<db_id>/<db_id>.sqlite`，附带 `database_description/<table>.csv`。

Spider / Spider-DK / Spider-Syn 因数据不可达不在范围内（论文表 5 因此无法复现）。

## 2. schema 产物（`scripts/build_schema.py` → `artifacts/schema/<split>.json`）

一次遍历三个来源，产出下游唯一需要的 schema 视图：

1. `*_tables.json`：表名（原始名 + 人类可读名）、列名、声明类型、主键、外键；
2. `database_description/*.csv`：`column_description` / `value_description`；
3. sqlite 本身：每表最多读 200 行，取每列前 3 个不同值作为 `-- Example Values`。

实测（dev / minidev）：**11 库 / 75 表 / 798 列**（与参考项目 `D:\JEV\exp_db_summary` 的
`bird_dev.json` 统计一致）。

```json
{"db_id": "california_schools",
 "tables": [{"name": "frpm", "name_human": "frpm",
   "primary_key": ["CDSCode"],
   "foreign_keys": [{"column": "CDSCode", "ref_table": "schools", "ref_column": "CDSCode"}],
   "columns": [{"name": "CDSCode", "type": "TEXT", "primary_key": true,
                "description": "CDSCode", "value_description": "",
                "samples": ["01100170109835", "..."]}]}]}
```

注意两个 BIRD 细节（都在代码里处理了）：

- `column_names_original[0]` 是 `["*","*"]` 哨兵，必须跳过；
- `primary_keys` 一般是列下标平铺列表，但**复合主键会嵌套**（如 `debit_card_specializing` 的
  `[1, 4, 8, 10, [19, 20]]`），解析时要展平。

## 3. DDL 渲染（`rsql/data/ddl.py`）

按论文附录 A.3 的 `CREATE TABLE` 风格输出，列注释里带描述与样例值：

```sql
CREATE TABLE frpm
(
CDSCode TEXT primary key, -- CDSCode; Example Values: `('01100170109835',)`
...
primary key (CDSCode),
foreign key (CDSCode) references schools(CDSCode),
);
```

规则：只渲染被保留的表；外键只在该目标表也在块内时才输出（避免悬空引用）；样例值按列类型决定
是否加引号（`INTEGER`/`REAL`/`BOOLEAN` 的数字不加）；`include_descriptions=false` 可只留样例值。

## 4. schema linking 四种模式（`rsql/linking/`）

论文用 Gemini-1.5-Pro（CHESS 方法）过滤 schema，并把过滤结果与 gold schema 求并用于训练。
本仓库把它做成可替换组件：

| 模式 | 实现 | 用在哪 |
|---|---|---|
| `heuristic` | 离线词形匹配 + 样例值命中 + 键列保底 | 冒烟、无网络的默认 |
| `llm` | shortlist → 一次 JSON 选择 → 校验丢弃幻觉 | 有 API 时的默认 |
| `gold` | 从 gold SQL 抽 schema 项 | **仅** FS-EX 与训练期 union |
| `union` | (llm 或 heuristic) ∪ gold | 训练默认（论文 §4.1） |
| `none` | 全库 schema | 对照 |

启发式打分的三条经验（都写进了 `linking/heuristic.py` 的 docstring）：

1. 表名/列名分词后在问题里出现就加分；
2. **列样例值**出现在问题里加 3 分（值检索信号，`Alameda`、`Contra Costa` 这类词靠它命中）；
3. 表还能从自己的列继承分数——否则 `frpm` 这种缩写表名永远匹配不上"Free Meal Count"。

实测（dev 前 5 题，`california_schools`）：启发式选 3 表 / 17–21 列，gold 选 2 表 / 4–6 列。
启发式偏宽（召回优先），这也是训练期 union 策略需要它的原因。

**缓存**：`artifacts/links/<split>_<mode>_<tag>.json`，键是 qid，`tag` 是链接模型名；`PROMPT_VERSION`
一变就写新文件，绝不混用旧结果。

## 5. 数据边界（硬约束）

- gold SQL 只出现在：奖励、评测、`gold`/`union` 链接、STaR 的 hint 与判对。
- 推理期 schema 只能来自 `llm` / `heuristic`；`rsql/inference/pipeline.py` 里不存在读取 gold 的路径
  （自纠提示只用执行报错，不用 gold）。
- `D:\JEV\BIRD` 以只读 URI 方式打开，代码里没有任何写操作。
