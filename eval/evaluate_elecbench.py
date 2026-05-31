"""
ElecBench 选择题评测脚本。

通过 OpenAI 兼容 API 调用多模态模型（vLLM / llama.cpp），评测固定 20 条 demo 数据，
输出逐条 JSON 结果和单模型 MD 报告。

用法:
    python eval/evaluate_elecbench.py \
        --api_base http://localhost:8000/v1 \
        --model_name qwen3-vl-8b-instruct \
        --dataset data/demo_20.csv \
        --image_dir data/images \
        --output results/vllm_bf16

产出:
    results/vllm_bf16.json    -- 逐条详细结果
    results/vllm_bf16.md      -- 单模型报告
"""

import os
import json
import base64
import time
import argparse
import csv
import sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from openai import OpenAI

# 将 eval/ 目录加入路径以导入同目录模块
sys.path.insert(0, str(Path(__file__).parent))
from answer_parser import extract_answer
from resource_monitor import ResourceMonitor


class ElecBenchEvaluator:
    """ElecBench 评测器"""

    def __init__(self, api_base: str, model_name: str,
                 dataset_path: str, image_dir: str,
                 output_prefix: str,
                 api_key: str = "EMPTY",
                 timeout: int = 120, max_retries: int = 3,
                 max_tokens: int = 512):
        self.api_base = api_base.rstrip("/")
        self.model_name = model_name
        self.dataset_path = dataset_path
        self.image_dir = image_dir
        self.output_prefix = output_prefix
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens

        self.client = OpenAI(api_key=api_key, base_url=self.api_base)
        self.records: list[dict] = []
        self.metrics: dict = {}

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)

    # ── 数据加载 ──
    def load_dataset(self) -> list[dict]:
        """加载 demo_20.csv，返回记录列表。"""
        records = []
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(row)
        print(f"[INFO] 加载数据: {len(records)} 条")
        return records

    # ── 图片编码 ──
    def encode_image(self, image_name: str) -> str:
        """将图片编码为 base64 data URL。"""
        # 尝试多种路径
        candidates = [
            os.path.join(self.image_dir, image_name),
            os.path.join(self.image_dir, os.path.basename(image_name)),
        ]
        for path in candidates:
            if os.path.exists(path):
                with open(path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                return f"data:image/jpeg;base64,{b64}"
        raise FileNotFoundError(f"图片未找到: {image_name} (search in {self.image_dir})")

    # ── Prompt 构造 ──
    def build_prompt(self, question: str, choices: str, hint: str = "") -> str:
        """构造多模态选择题 prompt。"""
        prompt = "你是一个电气工程专家。请仔细查看图片，回答以下选择题。\n\n"
        if hint and hint.strip() and "step-by-step" not in hint.lower():
            prompt += f"提示: {hint}\n\n"
        prompt += f"问题: {question}\n\n"
        prompt += f"选项:\n{choices}\n\n"
        prompt += "请先分析问题，然后给出你的答案。"
        prompt += "最终答案请以 '答案: X' 的格式输出，其中 X 是 A、B、C 或 D。"
        return prompt

    # ── API 调用 ──
    def call_api(self, image_path: str, question: str, choices: str, hint: str) -> dict:
        """单次 API 调用，返回 (response_text, time_to_first_token, total_time, tokens)"""
        try:
            image_url = self.encode_image(image_path)
        except FileNotFoundError as e:
            return {"error": str(e), "text": "", "ttft": 0, "total_time": 0, "tokens": 0}

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": self.build_prompt(question, choices, hint)},
                ],
            }
        ]

        for attempt in range(self.max_retries):
            try:
                t_start = time.time()
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=0.0,
                    stream=False,
                    timeout=self.timeout,
                )
                t_end = time.time()

                text = response.choices[0].message.content or ""
                total_time = t_end - t_start
                # vLLM/llama.cpp 兼容: 尝试获取 usage 信息
                usage = response.usage
                completion_tokens = usage.completion_tokens if usage else 0
                prompt_tokens = usage.prompt_tokens if usage else 0
                total_tokens = usage.total_tokens if usage else 0

                return {
                    "error": None,
                    "text": text,
                    "ttft": total_time,  # 非stream模式，ttft≈总延迟
                    "total_time": round(total_time, 3),
                    "completion_tokens": completion_tokens,
                    "prompt_tokens": prompt_tokens,
                    "total_tokens": total_tokens,
                }
            except Exception as e:
                print(f"  [WARN] 第 {attempt + 1}/{self.max_retries} 次尝试失败: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)  # 指数退避
                else:
                    return {
                        "error": str(e),
                        "text": "",
                        "ttft": 0,
                        "total_time": 0,
                        "completion_tokens": 0,
                        "prompt_tokens": 0,
                        "total_tokens": 0,
                    }

    # ── 评测主流程 ──
    def evaluate(self):
        """执行评测。"""
        records = self.load_dataset()
        self.records = []
        correct = 0
        total = 0
        total_time = 0.0
        total_tokens = 0
        errors = 0

        # 按类别/难度分组统计
        by_category = defaultdict(lambda: {"correct": 0, "total": 0})
        by_difficulty = defaultdict(lambda: {"correct": 0, "total": 0})

        # 资源监控
        monitor = ResourceMonitor(interval=1.0)
        monitor.start()

        print(f"\n{'='*60}")
        print(f"开始评测: {self.model_name}")
        print(f"API: {self.api_base}")
        print(f"{'='*60}\n")

        for i, rec in enumerate(records):
            idx = rec.get("index", str(i))
            question = rec.get("Question", "")
            choices = rec.get("Choices", "")
            hint = rec.get("Hint", "")
            imagepath = rec.get("imagepath", "")
            ground_truth = rec.get("answer", "").strip().upper()
            category = rec.get("category", "Unknown")
            difficulty = rec.get("difficult", "Unknown")

            print(f"[{i+1:2d}/{len(records)}] idx={idx} | cat={category} | diff={difficulty} | GT={ground_truth}", end=" ")

            result = self.call_api(imagepath, question, choices, hint)
            text = result["text"]
            predicted = extract_answer(text)
            is_correct = (predicted == ground_truth)

            if result["error"]:
                errors += 1
                print(f"❌ ERROR: {result['error'][:60]}")
            elif is_correct:
                print(f"✅ pred={predicted}")
            else:
                print(f"❌ pred={predicted} | GT={ground_truth}")

            # 记录
            record = {
                "index": idx,
                "category": category,
                "difficulty": difficulty,
                "ground_truth": ground_truth,
                "predicted": predicted,
                "is_correct": is_correct,
                "ttft_sec": result["ttft"],
                "total_time_sec": result["total_time"],
                "completion_tokens": result["completion_tokens"],
                "prompt_tokens": result["prompt_tokens"],
                "total_tokens": result["total_tokens"],
                "error": result["error"],
                # 仅保留前300字符用于检查
                "response_preview": text[:300] if text else "",
            }
            self.records.append(record)

            # 统计
            total += 1
            if is_correct:
                correct += 1
            total_time += result["total_time"]
            total_tokens += result["completion_tokens"]

            by_category[category]["total"] += 1
            if is_correct:
                by_category[category]["correct"] += 1

            by_difficulty[difficulty]["total"] += 1
            if is_correct:
                by_difficulty[difficulty]["correct"] += 1

        monitor.stop()
        resource_summary = monitor.summary()

        # ── 计算指标 ──
        overall_acc = correct / total if total > 0 else 0.0
        avg_time = total_time / total if total > 0 else 0.0
        avg_tokens = total_tokens / total if total > 0 else 0.0
        tokens_per_sec = total_tokens / total_time if total_time > 0 else 0.0

        category_acc = {}
        for cat, stats in sorted(by_category.items()):
            category_acc[cat] = {
                "accuracy": round(stats["correct"] / stats["total"], 4) if stats["total"] > 0 else 0,
                "correct": stats["correct"],
                "total": stats["total"],
            }

        difficulty_acc = {}
        for diff, stats in sorted(by_difficulty.items()):
            difficulty_acc[diff] = {
                "accuracy": round(stats["correct"] / stats["total"], 4) if stats["total"] > 0 else 0,
                "correct": stats["correct"],
                "total": stats["total"],
            }

        self.metrics = {
            "model": self.model_name,
            "api_base": self.api_base,
            "timestamp": datetime.now().isoformat(),
            "total_samples": total,
            "errors": errors,
            # 准确率
            "overall_accuracy": round(overall_acc, 4),
            "category_accuracy": category_acc,
            "difficulty_accuracy": difficulty_acc,
            # 速度
            "avg_time_sec": round(avg_time, 3),
            "total_time_sec": round(total_time, 1),
            "avg_completion_tokens": round(avg_tokens, 1),
            "total_completion_tokens": total_tokens,
            "tokens_per_sec": round(tokens_per_sec, 2),
            # 显存
            "peak_vram_mb": resource_summary["peak_vram_mb"],
            "avg_vram_mb": resource_summary["avg_vram_mb"],
            "peak_gpu_util_pct": resource_summary["peak_gpu_util_pct"],
            "avg_gpu_util_pct": resource_summary["avg_gpu_util_pct"],
            "monitor_duration_sec": resource_summary["duration_sec"],
        }

        # ── 输出 JSON ──
        json_path = f"{self.output_prefix}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "metrics": self.metrics,
                "records": self.records,
            }, f, ensure_ascii=False, indent=2)
        print(f"\n[INFO] JSON 已保存: {json_path}")

        # ── 输出 MD ──
        md_path = f"{self.output_prefix}.md"
        self._write_markdown(md_path, resource_summary)
        print(f"[INFO] MD  已保存: {md_path}")

        # ── 终端摘要 ──
        print(f"\n{'='*60}")
        print(f"评测完成: {self.model_name}")
        print(f"  总体准确率: {self.metrics['overall_accuracy']:.2%}  ({correct}/{total})")
        print(f"  平均耗时:   {self.metrics['avg_time_sec']:.3f}s")
        print(f"  Token/s:    {self.metrics['tokens_per_sec']:.1f}")
        print(f"  峰值显存:   {self.metrics['peak_vram_mb']:.0f} MB")
        print(f"{'='*60}")

    def _write_markdown(self, path: str, resource: dict):
        """生成单模型 Markdown 报告。"""
        m = self.metrics
        lines = [
            f"# ElecBench 评测报告 - {m['model']}",
            "",
            f"- **时间**: {m['timestamp']}",
            f"- **API**: {m['api_base']}",
            f"- **样本数**: {m['total_samples']}",
            "",
            "## 1. 总体指标",
            "",
            f"| 指标 | 数值 |",
            f"|------|------|",
            f"| 总体准确率 | {m['overall_accuracy']:.2%} ({sum(v['correct'] for v in m['category_accuracy'].values())}/{m['total_samples']}) |",
            f"| 平均单条耗时 | {m['avg_time_sec']:.3f} s |",
            f"| 总耗时 | {m['total_time_sec']:.1f} s |",
            f"| Token/s | {m['tokens_per_sec']:.1f} |",
            f"| 平均输出 Token | {m['avg_completion_tokens']:.0f} |",
            f"| 峰值显存 | {m['peak_vram_mb']:.0f} MB |",
            f"| 平均显存 | {m['avg_vram_mb']:.0f} MB |",
            f"| 峰值 GPU 利用率 | {m['peak_gpu_util_pct']:.0f}% |",
            f"| 平均 GPU 利用率 | {m['avg_gpu_util_pct']:.1f}% |",
            f"| 错误数 | {m.get('errors', 0)} |",
            "",
            "## 2. 按类别准确率",
            "",
            "| 类别 | 准确率 | 正确/总数 |",
            "|------|--------|-----------|",
        ]

        for cat, stats in m["category_accuracy"].items():
            lines.append(f"| {cat} | {stats['accuracy']:.2%} | {stats['correct']}/{stats['total']} |")

        lines += [
            "",
            "## 3. 按难度准确率",
            "",
            "| 难度 | 准确率 | 正确/总数 |",
            "|------|--------|-----------|",
        ]

        for diff, stats in m["difficulty_accuracy"].items():
            lines.append(f"| {diff} | {stats['accuracy']:.2%} | {stats['correct']}/{stats['total']} |")

        # 逐条结果
        lines += [
            "",
            "## 4. 逐条结果",
            "",
            "| # | ID | 类别 | 难度 | GT | Pred | 正确 | 耗时(s) |",
            "|---|----|------|------|----|------|------|---------|",
        ]

        for i, r in enumerate(self.records):
            emoji = "✅" if r["is_correct"] else "❌"
            lines.append(
                f"| {i+1} | {r['index']} | {r['category']} | {r['difficulty']} "
                f"| {r['ground_truth']} | {r['predicted']} | {emoji} | {r['total_time_sec']:.2f} |"
            )

        lines += [
            "",
            "## 5. 显存监控",
            "",
            f"- 监控时长: {resource.get('duration_sec', 0):.0f}s",
            f"- 采样次数: {resource.get('num_samples', 0)}",
            f"- 峰值 VRAM: {m['peak_vram_mb']:.0f} MB",
            f"- 平均 VRAM: {m['avg_vram_mb']:.0f} MB",
        ]

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


# ── CLI ──
def main():
    parser = argparse.ArgumentParser(description="ElecBench 选择题评测")
    parser.add_argument("--api_base", type=str, required=True, help="API 地址 (e.g. http://localhost:8000/v1)")
    parser.add_argument("--model_name", type=str, default="qwen3-vl-8b-instruct", help="模型名称")
    parser.add_argument("--api_key", type=str, default="EMPTY", help="API Key (vLLM/llama.cpp 用 EMPTY)")
    parser.add_argument("--dataset", type=str, default="data/demo_20.csv", help="demo CSV 路径")
    parser.add_argument("--image_dir", type=str, default="data/images", help="图片目录")
    parser.add_argument("--output", type=str, required=True, help="输出文件前缀 (e.g. results/vllm_bf16)")
    parser.add_argument("--timeout", type=int, default=120, help="单条超时(秒)")
    parser.add_argument("--max_tokens", type=int, default=512, help="最大输出 token")
    parser.add_argument("--max_retries", type=int, default=3, help="最大重试次数")
    args = parser.parse_args()

    evaluator = ElecBenchEvaluator(
        api_base=args.api_base,
        model_name=args.model_name,
        dataset_path=args.dataset,
        image_dir=args.image_dir,
        output_prefix=args.output,
        api_key=args.api_key,
        timeout=args.timeout,
        max_retries=args.max_retries,
        max_tokens=args.max_tokens,
    )
    evaluator.evaluate()


if __name__ == "__main__":
    main()
