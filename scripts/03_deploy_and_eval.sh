#!/bin/bash
# ============================================================
# 03_deploy_and_eval.sh - 评测编排
#
# 功能:
#   逐个部署模型 → 等待就绪 → 运行评测 → 停止模型
#   三种模型串行执行，避免显存冲突
#
# 部署:
#   1. vLLM bf16  (port 8000) → 评测 → 停止
#   2. vLLM Int4   (port 8001) → 评测 → 停止
#   3. llama.cpp   (port 8002) → 评测 → 停止
# ============================================================

set -e

PROJECT_DIR="/root/task5_lightweight_eval"
RESULTS_DIR="$PROJECT_DIR/results"
DATA_DIR="$PROJECT_DIR/data"
EVAL_SCRIPT="$PROJECT_DIR/eval/evaluate_elecbench.py"
LLAMA_DIR="/root/llama.cpp"

mkdir -p "$RESULTS_DIR"

# ── 工具函数 ──

wait_for_server() {
    local url="$1"
    local name="$2"
    local max_wait="${3:-300}"
    local waited=0

    echo "  ⏳ 等待 $name 就绪..."
    while [ $waited -lt $max_wait ]; do
        if curl -s "$url" > /dev/null 2>&1; then
            echo "  ✅ $name 就绪 (等待 ${waited}s)"
            return 0
        fi
        sleep 5
        waited=$((waited + 5))
        echo "  ... 已等待 ${waited}s"
    done
    echo "  ❌ $name 启动超时 (${max_wait}s)"
    return 1
}

stop_server() {
    local name="$1"
    local pid="$2"
    echo "  🛑 停止 $name (PID: $pid)..."
    kill $pid 2>/dev/null || true
    sleep 2
    kill -9 $pid 2>/dev/null || true
    # 等待显存释放
    echo "  ⏳ 等待显存释放..."
    sleep 5
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1
}

run_eval() {
    local model_name="$1"
    local api_base="$2"
    local output_prefix="$3"

    echo ""
    echo "  ========== 开始评测 =========="
    echo "  Model: $model_name"
    echo "  API:   $api_base"

    python3 "$EVAL_SCRIPT" \
        --api_base "$api_base" \
        --model_name "$model_name" \
        --dataset "$DATA_DIR/demo_20.csv" \
        --image_dir "$DATA_DIR/images" \
        --output "$RESULTS_DIR/$output_prefix" \
        --timeout 120 \
        --max_tokens 512

    echo "  ========== 评测完成 =========="
    echo ""
}


# ═══════════════════════════════════════════════
#  1. vLLM bf16 (port 8000)
# ═══════════════════════════════════════════════
echo ""
echo "============================================"
echo "  [1/3] vLLM bf16 部署 & 评测"
echo "============================================"

MODEL_PATH="/root/autodl-tmp/models/Qwen3-VL-8B-Instruct"

if [ -d "$MODEL_PATH" ]; then
    echo "启动 vLLM bf16 服务..."
    nohup python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" \
        --dtype bfloat16 \
        --port 8000 \
        --max-model-len 8192 \
        --gpu-memory-utilization 0.90 \
        --trust-remote-code \
        > "$RESULTS_DIR/vllm_bf16_server.log" 2>&1 &
    VLLM_BF16_PID=$!

    if wait_for_server "http://localhost:8000/health" "vLLM bf16"; then
        run_eval "qwen3-vl-8b-bf16" "http://localhost:8000/v1" "vllm_bf16"
    else
        echo "❌ vLLM bf16 启动失败，跳过评测"
    fi
    stop_server "vLLM bf16" $VLLM_BF16_PID
else
    echo "❌ 模型路径不存在: $MODEL_PATH，跳过 vLLM bf16"
fi


# ═══════════════════════════════════════════════
#  2. vLLM AWQ Int4 (port 8001)
# ═══════════════════════════════════════════════
echo ""
echo "============================================"
echo "  [2/3] vLLM AWQ-Int4 部署 & 评测"
echo "============================================"

MODEL_PATH="/root/autodl-tmp/models/Qwen3-VL-8B-Instruct-AWQ"

if [ -d "$MODEL_PATH" ]; then
    echo "启动 vLLM AWQ-Int4 服务..."
    nohup python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" \
        --dtype auto \
        --port 8001 \
        --max-model-len 8192 \
        --gpu-memory-utilization 0.90 \
        --quantization awq \
        --trust-remote-code \
        > "$RESULTS_DIR/vllm_int4_server.log" 2>&1 &
    VLLM_INT4_PID=$!

    if wait_for_server "http://localhost:8001/health" "vLLM AWQ-Int4"; then
        run_eval "qwen3-vl-8b-awq-int4" "http://localhost:8001/v1" "vllm_int4"
    else
        echo "❌ vLLM AWQ-Int4 启动失败，跳过评测"
    fi
    stop_server "vLLM AWQ-Int4" $VLLM_INT4_PID
else
    echo "❌ 模型路径不存在: $MODEL_PATH，跳过 vLLM AWQ-Int4"
fi


# ═══════════════════════════════════════════════
#  3. llama.cpp GGUF (port 8002)
# ═══════════════════════════════════════════════
echo ""
echo "============================================"
echo "  [3/3] llama.cpp GGUF 部署 & 评测"
echo "============================================"

MODEL_DIR="/root/autodl-tmp/models/Qwen3-VL-8B-Instruct-GGUF"
GGUF_FILE="$MODEL_DIR/qwen3-vl-8b-instruct-q4_k_m.gguf"
MMPROJ_FILE="$MODEL_DIR/mmproj-Qwen3-VL-8B-Instruct-f16.gguf"
LLAMA_SERVER="$LLAMA_DIR/build/bin/llama-server"

if [ -f "$GGUF_FILE" ] && [ -f "$MMPROJ_FILE" ] && [ -f "$LLAMA_SERVER" ]; then
    echo "启动 llama.cpp server..."
    nohup "$LLAMA_SERVER" \
        -m "$GGUF_FILE" \
        --mmproj "$MMPROJ_FILE" \
        --port 8002 \
        --host 0.0.0.0 \
        -ngl 99 \
        -c 4096 \
        > "$RESULTS_DIR/llamacpp_server.log" 2>&1 &
    LLAMACPP_PID=$!

    if wait_for_server "http://localhost:8002/health" "llama.cpp GGUF"; then
        run_eval "qwen3-vl-8b-gguf-q4km" "http://localhost:8002/v1" "llamacpp_gguf"
    else
        echo "❌ llama.cpp GGUF 启动失败，跳过评测"
    fi
    stop_server "llama.cpp GGUF" $LLAMACPP_PID
else
    echo "❌ GGUF 文件或 llama-server 不存在，跳过 llama.cpp GGUF"
    [ ! -f "$GGUF_FILE" ] && echo "  - 缺失: $GGUF_FILE"
    [ ! -f "$MMPROJ_FILE" ] && echo "  - 缺失: $MMPROJ_FILE"
    [ ! -f "$LLAMA_SERVER" ] && echo "  - 缺失: $LLAMA_SERVER"
fi


# ═══════════════════════════════════════════════
#  完成
# ═══════════════════════════════════════════════
echo ""
echo "============================================"
echo "  ✅ 评测编排完成"
echo "  结果目录: $RESULTS_DIR"
echo "============================================"
ls -la "$RESULTS_DIR"/*.json 2>/dev/null || echo "  (暂无JSON结果)"
