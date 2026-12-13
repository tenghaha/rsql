# 从问题到评测报告

训练和推理共用数据库描述、提示模板和 SQL 解析器。两条路径的关键差别在于何时可以读取参考答案。

| 阶段 | 入口与实现 | 产物 |
|---|---|---|
| 读取 BIRD | `scripts/build_schema.py` 调用 `rsql/data` | 表结构、列说明与样例值 |
| 选择表 | `rsql/linking/link.py` 调用链接器并缓存 | 表名列表和 DDL |
| 构造训练输入 | `rsql/training/dataset.py` | 问题、提示、数据库路径 |
| 训练 | `scripts/run_grpo.py` 调用 `GRPOTrainer` | 候选、奖励、优化记录和适配器 |
| 预测 | `scripts/run_inference.py` 调用 `rsql/inference/pipeline.py` | 提示和最终预测 |
| 评测 | `scripts/evaluate.py` 调用 `rsql/evaluation` | 逐题结果和 Markdown 报告 |

训练时可以将链接结果与参考 SQL 使用的表求并集。推理时先生成、纠错和选择，再记录参考答案供离线评测。选择器只使用候选和数据库执行结果。

排查错误时，先查 `prompts.jsonl` 是否包含所需表，再查 `predictions.jsonl` 中的原始输出和提取结果，最后对照 `eval_details.json` 中的执行错误。模型实际输入还受 token 上限影响。
