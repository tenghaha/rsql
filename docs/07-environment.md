# Linux 服务器准备

目标机器有 4 张 A100 40 GB。当前实现每个进程占用一张卡，建议先选择空闲卡完成两题验证。第二张卡可用于独立实验，不会自动加速同一次训练。

## 部署源码

将部署包上传到指定主机，在新目录解压。包内没有数据、模型、密钥或旧缓存。以下示例假定安装了 Conda，并已有名为 `rsql` 的 Linux 环境，内含 Python 3.11 和支持 CUDA 的 PyTorch 2.5.1 及其依赖。不要将 Windows 环境复制到 Linux。

```bash
mkdir reasoning_sql && cd reasoning_sql
tar -xzf ../reasoning_sql-a100.tar.gz
conda run -n rsql python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
conda run -n rsql python -m pip install --no-deps -r requirements.txt
conda run -n rsql python -m pip check
```

安装前先确认 torch 版本与清单一致，防止替换 CUDA 构建。若缺少第三方依赖，按 pip check 的结果逐项用 `--no-deps` 补齐。依赖版本以开发环境为依据，尚未在目标服务器验证。

## 路径和设备

```bash
export BIRD_ROOT=/data/BIRD
export MODEL_PATH=/data/models/Qwen2.5-Coder-3B-Instruct
nvidia-smi
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 conda run -n rsql python scripts/check_env.py
conda run -n rsql python -m pytest -m "not gpu and not net"
```

将示例路径换成实际挂载目录。模型目录需含配置、分词器与完整 safetensors 权重，自检只初查配置和权重文件。环境变量也可写入项目根目录的私有 `.env`。优先级从高到低为命令行 `--set`、环境变量、`.env`、实验 YAML、base.yaml。

直接使用物理卡时，训练和推理命令传 `--gpu 2`，进程内部会显示为 cuda:0。如果集群调度器已分配设备，直接使用训练和推理入口并省略 `--gpu`，保留调度器的可见卡设置。不要对单进程入口使用 torchrun。

正式训练及 LLM 链接需要 `OPENAI_API_KEY`、`OPENAI_API_BASE`、`OPENAI_API_MODEL`。仅通过环境变量或权限为 600 的 `.env` 配置。服务需要兼容 chat/completions。链接会发送问题和数据库描述，评审会发送参考 SQL 和候选 SQL，运行前确认数据授权、服务地址与费用。

旧版 Windows 验证使用从 torch121 整目录复制的 rsql 环境，因自动依赖解析曾替换 CUDA torch，项目保留安装时指定 `--no-deps` 的约束。

训练集筛选另用两套独立配置，见[双评审设置](09-usage-manual.md#2-准备正式训练数据)。
