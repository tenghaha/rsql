# 09 · 使用手册

约定：所有命令在 `D:\reasoning_sql` 下执行，环境用 `conda run -n rsql python ...`（或直接
`%USERPROFILE%\.conda\envs\rsql\python.exe`，更快）。中文控制台先 `chcp 65001`。

## 1. 建环境 / 自检 / 冒烟

```bat
scripts\prepare_env.cmd                    :: 复制环境 + 装包 + 下权重 + 自检
conda run -n rsql python scripts\check_env.py
conda run -n rsql python -m pytest -m "not gpu and not net" -q
scripts\smoke_all.cmd --offline            :: 只跑离线阶段（无 GPU 也能过）
scripts\smoke_all.cmd                      :: 离线 + 4 个 GPU 阶段
```

## 2. 数据与 schema

```bat
:: schema 产物（11 库约 1 秒）
conda run -n rsql python scripts\build_schema.py --split dev
conda run -n rsql python scripts\build_schema.py --split minidev
conda run -n rsql python scripts\build_schema.py --split train      :: 69 库
conda run -n rsql python scripts\build_schema.py --split dev --db california_schools

:: schema linking（结果落 artifacts/links/，训练与评测直接复用）
conda run -n rsql python scripts\build_links.py --split dev --limit 5 --mode heuristic
conda run -n rsql python scripts\build_links.py --split dev --limit 5 --mode gold
conda run -n rsql python scripts\build_links.py --split dev --limit 50 --mode llm
```

## 3. 训练

```bat
:: GRPO 冒烟（2 步，G=2；mock judge 不花钱）
conda run -n rsql python scripts\run_grpo.py --config configs\grpo_3b_smoke.yaml ^
    --split dev --limit 2 --prompt-limit 2 --steps 2 --group-size 2 --max-new-tokens 128

:: 想要"有信号"的一步：用 answer-only 提示词 + 采样温度 0.8
conda run -n rsql python scripts\run_grpo.py --config configs\grpo_3b_smoke.yaml ^
    --split dev --limit 2 --prompt-limit 1 --steps 1 --group-size 2 --max-new-tokens 128 ^
    --set rewards.format.require_reasoning=false --set grpo.temperature=0.8

:: 表 1 消融（先生成配置）
conda run -n rsql python scripts\make_ablation_configs.py
conda run -n rsql python scripts\run_grpo.py --config configs\ablations\exe_syn.yaml --limit 2 --steps 2

:: SFT / STaR-SFT 基线
conda run -n rsql python scripts\build_sft_data.py --split dev --limit 4
conda run -n rsql python scripts\run_sft.py --split dev --data artifacts\sft\dev.jsonl --steps 2
conda run -n rsql python scripts\build_star_data.py --split dev --limit 2 --teacher mock
conda run -n rsql python scripts\run_sft.py --split dev --data artifacts\star\dev.jsonl --steps 2
```

产物在 `outputs/runs/<时间戳>_<tag>/`：`run.json`、`train_metrics.jsonl`、`completions.jsonl`、
`checkpoint-*/`、`final/`。

## 4. 推理与评测

```bat
:: mock 后端（验证管线）
conda run -n rsql python scripts\run_inference.py --config configs\infer_mock_smoke.yaml --split minidev --limit 5

:: 3B 4bit 真模型；--adapter 挂训练产物
conda run -n rsql python scripts\run_inference.py --config configs\infer_3b_smoke.yaml --split minidev --limit 1
conda run -n rsql python scripts\run_inference.py --config configs\infer_3b_smoke.yaml ^
    --split minidev --limit 1 --adapter outputs\runs\<run>\final

:: 多候选 + 执行一致性投票 + 自纠
conda run -n rsql python scripts\run_inference.py --config configs\infer_3b_smoke.yaml ^
    --split minidev --limit 3 --num-candidates 4 --selection exec_vote --self-correct

:: 评测（指向 run 目录里的 predictions.jsonl）
conda run -n rsql python scripts\evaluate.py --config configs\eval_bird.yaml ^
    --split minidev --records outputs\runs\<run>\predictions.jsonl
```

`evaluate.py` 写 `report.md`（总体 + 难度分层 + 分库 + 论文参照 + 失败样例）和 `eval_details.json`。

## 5. 常用参数

| 参数 | 含义 |
|---|---|
| `--limit N` | 限量；不带 `--allow-full` 时 N>200 会被拒绝 |
| `--offset / --db / --difficulty` | 切片 |
| `--link-mode {llm,heuristic,gold,union,none}` | 覆盖 `linking.mode` |
| `--judge {mock,openai}` | 覆盖 `rewards.judge.provider` |
| `--set KEY=VALUE` | 覆盖任意点号配置，值会解析成 bool/int/float/list |
| `--backend {hf,openai,mock}` | 推理后端 |
| `--adapter PATH` | 挂 LoRA 适配器 |
| `--allow-full` | 解除限量闸门（本机不要用） |

## 6. 配置速查（`configs/base.yaml`）

| 段 | 关键键 |
|---|---|
| `paths` | `bird_root` / `artifacts` / `outputs` / `models` |
| `split` | 每个分片的 `questions` / `tables` / `databases` |
| `schema` | `sample_scan_rows` / `sample_values` / `max_sample_chars` |
| `executor` | `timeout_seconds` / `mode` / `numeric_ndigits` |
| `rewards` | `enabled` / `weights` / `ngram{n,unit}` / `syntax.require_exec` / `format.require_reasoning` / `judge{provider,upper,max_calls,cache}` |
| `llm` | `*_env`（密钥用哪个环境变量）/ `temperature` / `max_tokens` / `extra_body` |
| `linking` | `mode` / `max_tables` / `max_columns_per_table` / `union_with_heuristic` |
| `model` | `path` / `load_in_4bit` / `lora` / `max_prompt_tokens` |
| `grpo` | `group_size` / `epochs` / `learning_rate` / `epsilon` / `beta` / `advantage_scale` / `logits_chunk` / `max_new_tokens` |
| `sft` | `learning_rate` / `epochs` / `max_length` |
| `star` | `teacher` / `attempts` |
| `inference` | `backend` / `num_candidates` / `selection` / `self_correct` / `link_mode` / `max_new_tokens` |
| `run` | `seed` / `limit` / `allow_full` |

## 7. 故障排查

| 现象 | 原因 / 处理 |
|---|---|
| `CUDA not available` | torch 被 pip 换成了 CPU 版；重跑 `scripts\prepare_env.cmd`，之后装包必须 `--no-deps` |
| `ModuleNotFoundError: BloomPreTrainedModel` / `torchvision::nms` | torchvision 与 torch 不匹配；`python -m pip uninstall -y torchvision` |
| OOM（< 3 GB free） | 关掉占显存的程序；或降 `grpo.max_new_tokens` / `group_size` / `logits_chunk`，换 1.5B |
| 生成结果是乱码/重复 token | 检查是否在 `model.train()` 状态下 generate（本项目已修，见 docs/05 §3） |
| `pred_sql` 为空 | 多半是 `max_new_tokens` 太小，答案在 `<answer>` 之前被截断；看 `raw_output` |
| `refusing to ... without a limit` | 限量闸门，给 `--limit`（>200 需 `--allow-full`） |
| `missing schema artefact` | 先跑 `scripts\build_schema.py --split <split>` |
| `judge provider 'openai' unavailable` | `.env` 里三个变量缺失；或先用 `--judge mock` |
| 中文日志乱码 | `chcp 65001` |
| `conda run` 没有输出、卡住 | 直接用 `%USERPROFILE%\.conda\envs\rsql\python.exe` 跑同一脚本 |

## 8. 加新实验的规矩

1. 复制一个 YAML 到 `configs/`，不要改 `base.yaml` 的默认值去迁就单次实验。
2. 输出目录由脚本自动建（带时间戳），不覆盖别人的 run。
3. 动了奖励/训练/提示词，同步改 `docs/02`、`docs/03`（或 `docs/05`）并跑离线单测。
4. gold SQL 不进推理路径——这是一条硬边界，评审时先看这里。
