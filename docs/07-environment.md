# 07 · 环境（本机实测）

## 1. 结论

| 组件 | 版本 | 备注 |
|---|---|---|
| conda env | `rsql` | 从 `torch121` **整目录复制**而来（理由见 §3） |
| python | 3.10.19 | |
| GPU | RTX 4070 Laptop，8.19 GB，capability (8,9) | 桌面占用 2.9–4.8 GB，**空闲常只有 3–5 GB** |
| torch | 2.5.1 + cu121 | `torch.cuda.is_available()=True` |
| transformers | 4.57.3 | Qwen2.5 支持 |
| peft | 0.21.3 | LoRA |
| bitsandbytes | 0.48.2 | Windows wheel，4bit NF4 |
| accelerate | 1.12.0 | `device_map` 加载 |
| sqlglot | 28.10.1 | 解析/方言/scope 遍历 |
| tokenizers / safetensors / numpy / hub | 0.22.1 / 0.7.0 / 2.0.1 / 0.36.0 | |
| pytest | 9.2.0 | |

模型（ModelScope 下载，已验证 `MANIFEST.json completed`）：

| 模型 | 体积 | 文件数 |
|---|---|---|
| Qwen2.5-Coder-3B-Instruct | 6.18 GB | 12 |
| Qwen2.5-Coder-1.5B-Instruct | 3.10 GB | 10 |

## 2. 网络实测（决定了技术栈）

| 源 | 实测 | 结论 |
|---|---|---|
| `huggingface.co` | 不可达 | 不能用官方 hub |
| `hf-mirror.com` | 186 KB/s（7 MB 文件 37 s） | 6 GB 权重需 ~9 小时，弃用 |
| `download.pytorch.org`（cu128 wheel） | 372 KB/s | 3 GB 重新装 torch 需数小时，弃用 |
| `mirrors.aliyun.com/pytorch-wheels` | 82 KB/s | 同上，弃用 |
| `mirrors.aliyun.com/pypi`（pip 默认源） | 快 | 用它装小包 |
| `pypi.org` | 可达 | |
| `www.modelscope.cn`（模型） | **3.5–7 MB/s** | 用它下权重 |
| DeepSeek（`.env` 的 OpenAI 兼容端点） | 可达 | schema linking / judge / STaR 教师 |

## 3. 为什么不用 `conda create --clone`

第一次 `conda create -n rsql --clone torch121` 大约 8 分钟就完成；但随后一次
`pip install peft bitsandbytes` 把 **CUDA 版 torch 换成了 PyPI 的 CPU 版 torch 2.14.1**
（`cuda False`），环境报废。重建时 `--clone` 变得极慢（实测 ~0.1 GB/min，8.5 GB 要一个多小时），
所以改用：

```bat
robocopy %USERPROFILE%\.conda\envs\torch121 %USERPROFILE%\.conda\envs\rsql /MIR /MT:16
rsql\python.exe -m pip install --no-deps peft==0.21.3 bitsandbytes==0.48.2 pytest==9.2.0 sqlglot==28.10.1
rsql\python.exe -m pip install pluggy iniconfig psutil tomli
```

两条纪律：

1. **复制而不是重装 torch**：CUDA 版 torch 在弱网下装不回来。
2. **`--no-deps` 装新包**：`bitsandbytes` 的新版本会要求更高 torch，pip 会顺手把 torch 升级成
   CPU 版，这是踩过的坑（`requirements.txt` 因此固定 `bitsandbytes==0.48.2`）。

另外从环境里移除了 `torchvision 0.20.1`：它与 torch 2.5.1 不匹配
（`operator torchvision::nms does not exist`），会让 `transformers` 的 vision 探测直接抛错。
本项目只做文本，不需要它。

## 4. 其它环境细节

- **TensorFlow 探测**：`torch121` 里装了 TF/Flax，`transformers` 导入时会探测并拖慢启动。
  `rsql/__init__.py` 在导入前设 `USE_TF=0 / USE_FLAX=0`，torch-only。
- **Windows 执行策略**：本机 PowerShell 拒绝未签名 `.ps1`（`AllSigned`），因此入口脚本都是
  `.cmd`（`scripts/prepare_env.cmd`、`scripts/smoke_all.cmd`），内部调用 `python`，不改机器策略。
- **控制台编码**：脚本输出是 UTF-8。若在中文控制台看到乱码，先 `chcp 65001`。
- **`.env`**：从 `D:\JEV\.env` 复制而来，只有 `OPENAI_API_KEY / OPENAI_API_BASE / OPENAI_API_MODEL`
  三项被读取（外加参考项目的 `JEV_*`，本仓库不用）。`.env` 已进 `.gitignore`。

## 5. 一键自检

```bat
conda run -n rsql python scripts\check_env.py
```

输出块：packages / gpu（显存与 capability）/ BIRD 数据路径 / 模型权重（体积 + MANIFEST 完整性）/
密钥变量名（只打印名字，不打印值）。退出码 0 表示"包 + 数据"就绪。
