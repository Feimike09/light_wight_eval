# ElecBench 轻量化评测 - Qwen3-VL-8B-Instruct 量化对比

在 AutoDL 3090 (24GB VRAM) 上对比三种量化配置的推理性能：
- **vLLM bf16** - 原始精度
- **vLLM AWQ-Int4** - AWQ 4-bit 量化
- **llama.cpp GGUF Q4_K_M** - GGUF 4-bit 量化

## 1. 快速开始

### 前提条件

- **AutoDL 实例**: RTX 3090 (24GB VRAM)
- **预装镜像**: PyTorch 2.8.0 + Python 3.12 + CUDA 12.8 + Ubuntu 22.04
- **数据盘**: 已挂载 `/root/autodl-tmp/`（至少 50GB 可用空间）

### 一键运行

```bash
# 1. 克隆项目
cd /root
git clone <your-github-repo-url> task5_lightweight_eval
cd task5_lightweight_eval

# 2. 授予执行权限
chmod +x run_all.sh scripts/*.sh

# 3. 一键运行（约60-100分钟）
bash run_all.sh
```

## 2. 项目结构

```
task5_lightweight_eval/
├── README.md                    # 本文档
├── run_all.sh                   # 一键运行入口
├── requirements.txt             # Python 依赖
│
├── configs/
│   └── models.yaml              # 模型配置（路径、端口、参数）
│
├── scripts/
│   ├── 01_setup_env.sh          # 环境搭建（安装依赖、编译llama.cpp）
│   ├── 02_download_models.py    # 从ModelScope下载模型到数据盘
│   ├── 03_deploy_and_eval.sh    # 逐个部署模型 → 评测 → 停止
│   └── 04_generate_report.py    # 汇总三份评测结果，生成对比MD
│
├── eval/
│   ├── evaluate_elecbench.py    # 核心评测脚本（API调用、评分、报告）
│   ├── resource_monitor.py      # GPU显存/利用率监控
│   └── answer_parser.py         # A/B/C/D答案提取
│
├── data/
│   ├── extract_demo.py          # 本地数据抽取脚本（仅执行一次）
│   ├── demo_20.csv              # 20条固定测试数据
│   └── images/                  # 对应图片
│
└── results/                     # 评测结果（运行时生成）
    ├── vllm_bf16.json
    ├── vllm_int4.json
    ├── llamacpp_gguf.json
    └── eval_summary.md          # ★ 汇总对比报告
```

## 3. 运行流程

```
run_all.sh
  ├── Step 1: 环境搭建 (~20min)
  │   ├── 检查预装环境
  │   ├── pip install 依赖 (vllm, openai, pandas, modelscope...)
  │   └── 编译 llama.cpp (CUDA版)
  │
  ├── Step 2: 模型下载 (~30-60min)
  │   ├── Qwen3-VL-8B-Instruct (bf16, ~16GB) → /root/autodl-tmp/models/
  │   ├── Qwen3-VL-8B-Instruct-AWQ (int4, ~5GB) → /root/autodl-tmp/models/
  │   └── Qwen3-VL-8B-Instruct-GGUF (gguf+mmproj, ~5GB) → /root/autodl-tmp/models/
  │
  ├── Step 3: 部署&评测 (~10-20min)
  │   ├── vLLM bf16 :8000 → 评测 → 停止
  │   ├── vLLM Int4  :8001 → 评测 → 停止
  │   └── llama.cpp  :8002 → 评测 → 停止
  │
  └── Step 4: 汇总报告 (<1min)
      └── 生成 results/eval_summary.md
```

## 4. 手动分步执行

如果某个步骤失败，可以单独重跑：

```bash
# 仅环境搭建
bash scripts/01_setup_env.sh

# 仅模型下载
python3 scripts/02_download_models.py

# 仅部署和评测
bash scripts/03_deploy_and_eval.sh

# 仅生成报告
python3 scripts/04_generate_report.py
```

## 5. 评测指标

| 维度 | 指标 | 说明 |
|------|------|------|
| 准确率 | 总体准确率 | 20条正确率 |
| 准确率 | 按领域准确率 | 10个电气工程领域分别统计 |
| 准确率 | 按难度准确率 | easy/medium/hard 三级 |
| 速度 | 平均延迟 | 单条推理平均耗时 |
| 速度 | Token/s | 每秒生成Token数 |
| 资源 | 峰值显存 | 推理过程中VRAM峰值 |
| 资源 | GPU利用率 | 推理过程中GPU利用率 |

## 6. 模型配置

| 配置 | 部署 | 模型 | 端口 | 预估VRAM |
|------|------|------|------|----------|
| bf16 | vLLM | Qwen3-VL-8B-Instruct | 8000 | ~16GB |
| Int4 | vLLM | Qwen3-VL-8B-Instruct-AWQ | 8001 | ~5-6GB |
| GGUF | llama.cpp | Q4_K_M + mmproj | 8002 | ~5-6GB |

## 7. 常见问题

**Q: vLLM 启动失败？**
- 检查显存: `nvidia-smi`
- 检查日志: `cat results/vllm_bf16_server.log`
- 尝试减少 `--gpu-memory-utilization 0.90` 为 `0.80`
- 尝试减少 `--max-model-len 8192` 为 `4096`

**Q: llama.cpp 编译失败？**
- 确认CUDA安装: `nvcc --version`
- 手动编译:
  ```bash
  cd /root/llama.cpp && rm -rf build && mkdir build && cd build
  cmake .. -DGGML_CUDA=ON -DLLAMA_CURL=ON
  make -j $(nproc)
  ```

**Q: 模型下载慢？**
- ModelScope 国内网络一般较快，如果慢可设置代理
- 可从 HuggingFace 镜像下载: `export HF_ENDPOINT=https://hf-mirror.com`

**Q: 如何只测某个模型？**
- 直接编辑 `scripts/03_deploy_and_eval.sh`，注释掉不需要的模型部分

## 8. License

本项目用于学术研究，数据集 ElecBench 版权归原作者所有。
