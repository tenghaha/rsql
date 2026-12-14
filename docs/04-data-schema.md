# 数据和 schema 边界

将 `BIRD_ROOT` 指向 BIRD 根目录。原始 JSON、SQLite 和 CSV 只读，处理结果写到项目的 `artifacts/`。

| 分片 | 问题 | 表信息 | 数据库目录 |
|---|---|---|---|
| train | train/train.json | train/train_tables.json | train/train_databases |
| dev | dev_20240627/dev.json | dev_20240627/dev_tables.json | dev_20240627/dev_databases |
| minidev（可选） | MINIDEV/mini_dev_sqlite.json | MINIDEV/dev_tables.json | MINIDEV/dev_databases |

每个数据库目录下应有 `<db_id>/<db_id>.sqlite`。如果服务器目录不同，修改实验 YAML 的 `split`。训练集缺少 question_id 时按原始行号编号，筛选之后保留原编号。

## 问题能看到什么

`build_schema.py` 将表名、主外键、列描述和样例值组织成 DDL。限量构建只读取前 N 题需要的库，并合并已有产物。用偏移量或指定数据库时，需提前覆盖对应的库。

- `heuristic` 按问题和提示中的词选择表，无需网络。
- `llm` 让模型从候选表中选择，默认合并启发式结果。显式选择 LLM 时，请求失败、截断或无法提取有效表会报错。当前渲染器保留入选表的全部列。
- `union` 在训练时补入参考 SQL 使用的表。没有配置可用的 API 时，离线 union 使用启发式链接。缓存记录合并前的来源。此操作提高覆盖率，也会使训练输入比推理更容易。
- `gold` 仅用于离线分析正确 schema 或构造训练并集。常规推理入口拒绝 gold、union 和全库模式。

链接缓存按分片、模式和模型标签区分。更换数据版本、链接参数或服务端模型后，请设置独立的 `paths.artifacts` 并重建 schema。不要让两个进程同时写同一份缓存。
