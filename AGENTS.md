# reasoning_sql 开发规范

1. 环境：所有命令用 `conda run -n rsql python ...` 执行，或直接
   `%USERPROFILE%\.conda\envs\rsql\python.exe`（更快）。`rsql` 是从 `torch121` **整目录复制**
   出来的环境（不是 `conda create --clone`），细节见 `docs/07-environment.md`；**装新包必须带
   `--no-deps`**，否则 pip 会把 CUDA 版 torch 换成 CPU 版。新增运行依赖须同步 `requirements.txt`。

2. 数据边界：`D:\JEV\BIRD` 只读引用，不得写入或删除。gold SQL 只用于奖励/评测/离线构造训练
   数据，**不得**进入推理期的 schema linking 或 prompt。推理期 schema 只能来自
   `linking` 模块（`llm`/`heuristic`），`gold` 模式只用于 FS-EX 与训练期的 `union`。

3. 论文保真：奖励与训练循环以论文 Algorithm 1（附录 A.7）与 A.1 超参为契约。改动
   `rsql/rewards/*`、`rsql/training/grpo.py`、`rsql/prompts/templates.py` 任一处，必须同步更新
   `docs/02-method.md` / `docs/03-rewards.md` / `docs/05-training.md`，并跑 `pytest -m "not gpu and not net"`。

4. 验证纪律：本机只有一张 8GB 消费级显卡（实测空闲约 5GB），**禁止全量训练、全量推理、
   全量评测**。远端入口默认全量。本机须用 `--dry-run` 或 `--limit N` 只跑单条或少量样例。

5. 密钥：只从环境变量或 `.env` 读取，不写入配置、日志、报告或提交。

6. 语言风格：中文、专业但简洁，先说结论再给依据；文档保留公式与逻辑内核，不堆砌术语。
