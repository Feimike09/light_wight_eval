#!/bin/bash
# ============================================================
# 01_setup_env.sh - AutoDL 环境搭建
# 
# 功能:
#   1. 检查预装环境 (PyTorch 2.8.0, Python 3.12, CUDA 12.8)
#   2. 安装 Python 额外依赖
#   3. 从源码编译安装 llama.cpp (CUDA 版)
#
# 注意:
#   - 不重装 PyTorch，使用 AutoDL 预装版本
#   - llama.cpp 编译较慢（约10-15分钟），请耐心等待
# ============================================================

set -e

echo "============================================"
echo "  Step 1: 环境搭建"
echo "============================================"

# ── 1.1 检查预装环境 ──
echo ""
echo "[1/4] 检查预装环境..."
echo "  Python: $(python3 --version)"
echo "  CUDA:   $(nvcc --version 2>/dev/null | grep release | awk '{print $5,$6}' || echo '未检测到nvcc')"
echo "  GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo '未检测到GPU')"

# ── 1.2 安装 Python 依赖 ──
echo ""
echo "[2/4] 安装 Python 依赖..."
cd /root/task5_lightweight_eval
pip install openai pandas modelscope pyyaml pynvml -q
pip install vllm -q

echo "  Python 依赖安装完成"

# ── 1.3 编译安装 llama.cpp ──
echo ""
echo "[3/4] 编译安装 llama.cpp (CUDA 版)..."
LLAMA_DIR="/root/llama.cpp"

if [ -d "$LLAMA_DIR" ]; then
    echo "  llama.cpp 已存在，跳过克隆"
else
    git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "$LLAMA_DIR"
fi

cd "$LLAMA_DIR"
mkdir -p build
cd build

cmake .. \
    -DGGML_CUDA=ON \
    -DLLAMA_CURL=ON \
    -DGGML_CUDA_F16=ON \
    -DCMAKE_BUILD_TYPE=Release

make -j$(nproc) llama-server llama-cli

echo "  llama.cpp 编译完成"
echo "  二进制位置: $(which llama-server 2>/dev/null || echo "$LLAMA_DIR/build/bin/llama-server")"

# ── 1.4 验证 ──
echo ""
echo "[4/4] 验证安装..."
python3 -c "import torch; print(f'  PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
python3 -c "import vllm; print(f'  vLLM:   {vllm.__version__}')"
python3 -c "import openai; print(f'  openai:  {openai.__version__}')"
python3 -c "import modelscope; print(f'  modelscope: {modelscope.__version__}')"

echo ""
echo "============================================"
echo "  ✅ 环境搭建完成!"
echo "============================================"
