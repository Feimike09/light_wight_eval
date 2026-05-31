#!/usr/bin/env python3
"""
04_generate_report.py - 汇总对比报告生成。

读取 results/ 下的三份评测 JSON 结果，生成汇总对比 MD 文档。
"""

import json
import os
from pathlib import Path
from datetime import datetime


def load_result(prefix: str) -> dict | None:
    """加载单模型评测结果。"""
    json_path = f"{prefix}.json"
    if not os.path.exists(json_path):
        print(f"  [WARN] 找不到: {json_path}")
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("metrics", data)


def main():
    results_dir = Path(__file__).parent.parent / "results"

    configs = [
        ("vllm_bf16", "vLLM bf16", "results/vllm_bf16"),
        ("vllm_int4", "vLLM AWQ-Int4", "results/vllm_int4"),
        ("llamacpp_gguf", "llama.cpp GGUF Q4_K_M", "results/llamacpp_gguf"),
    ]

    # 加载结果
    loaded = []
    for key, label, prefix in configs:
        metrics = load_result(str(results_dir / os.path.basename(prefix)))
        if metrics:
            loaded.append((key, label, metrics))
            print(f"  [OK] 加载: {label}")

    if not loaded:
        print("[ERROR] 没有找到任何评测结果，无法生成报告")
        return

    n = len(loaded)

    # ── 生成 Markdown ──
    lines = [
        f"# ElecBench 轻量化评测汇总报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**评测模型数**: {n}",
        f"**评测样本数**: {loaded[0][2].get('total_samples', 'N/A')} 条",
        "",
        "## 1. 总体对比",
        "",
        "| 指标 | " + " | ".join(label for _, label, _ in loaded) + " |",
        "|------|" + "|".join("------" for _ in loaded) + "|",
    ]

    # 准确率
    acc_row = "| 总体准确率 | " + " | ".join(
        f"{m.get('overall_accuracy', 0):.2%}" for _, _, m in loaded
    ) + " |"
    lines.append(acc_row)

    # 速度指标
    for key_metric, label in [
        ("avg_time_sec", "平均延迟 (s)"),
        ("tokens_per_sec", "Token/s"),
        ("avg_completion_tokens", "平均输出 Token"),
    ]:
        vals = []
        for _, _, m in loaded:
            v = m.get(key_metric, 0)
            if isinstance(v, float):
                vals.append(f"{v:.2f}")
            else:
                vals.append(f"{v}")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    # 显存指标
    for key_metric, label, unit in [
        ("peak_vram_mb", "峰值显存", "MB"),
        ("avg_vram_mb", "平均显存", "MB"),
        ("peak_gpu_util_pct", "峰值GPU利用率", "%"),
    ]:
        vals = []
        for _, _, m in loaded:
            v = m.get(key_metric, 0)
            vals.append(f"{v:.0f} {unit}")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    # 按类别对比
    lines += [
        "",
        "## 2. 按类别准确率对比",
        "",
    ]

    # 收集所有类别
    all_cats = set()
    for _, _, m in loaded:
        all_cats.update(m.get("category_accuracy", {}).keys())
    all_cats = sorted(all_cats)

    if all_cats:
        lines.append("| 类别 | " + " | ".join(label for _, label, _ in loaded) + " |")
        lines.append("|------|" + "|".join("------" for _ in loaded) + "|")
        for cat in all_cats:
            accs = []
            for _, _, m in loaded:
                cat_data = m.get("category_accuracy", {}).get(cat, {})
                acc = cat_data.get("accuracy", 0) if cat_data else 0
                total = cat_data.get("total", 0) if cat_data else 0
                accs.append(f"{acc:.2%} ({total})")
            lines.append(f"| {cat} | " + " | ".join(accs) + " |")

    # 按难度对比
    lines += [
        "",
        "## 3. 按难度准确率对比",
        "",
    ]

    all_diffs = set()
    for _, _, m in loaded:
        all_diffs.update(m.get("difficulty_accuracy", {}).keys())
    all_diffs = sorted(all_diffs)

    if all_diffs:
        lines.append("| 难度 | " + " | ".join(label for _, label, _ in loaded) + " |")
        lines.append("|------|" + "|".join("------" for _ in loaded) + "|")
        for diff in all_diffs:
            accs = []
            for _, _, m in loaded:
                diff_data = m.get("difficulty_accuracy", {}).get(diff, {})
                acc = diff_data.get("accuracy", 0) if diff_data else 0
                total = diff_data.get("total", 0) if diff_data else 0
                accs.append(f"{acc:.2%} ({total})")
            lines.append(f"| {diff} | " + " | ".join(accs) + " |")

    # 工程指标详细对比
    lines += [
        "",
        "## 4. 工程指标详细对比",
        "",
        "| 指标 | " + " | ".join(label for _, label, _ in loaded) + " |",
        "|------|" + "|".join("------" for _ in loaded) + "|",
    ]

    for key_metric, label, fmt in [
        ("total_time_sec", "总耗时 (s)", ".1f"),
        ("avg_time_sec", "平均单条耗时 (s)", ".3f"),
        ("total_completion_tokens", "总输出 Token", "d"),
        ("tokens_per_sec", "Token/s", ".1f"),
        ("peak_vram_mb", "峰值 VRAM (MB)", ".0f"),
        ("avg_vram_mb", "平均 VRAM (MB)", ".0f"),
        ("peak_gpu_util_pct", "峰值 GPU 利用率 (%)", ".0f"),
        ("avg_gpu_util_pct", "平均 GPU 利用率 (%)", ".1f"),
        ("monitor_duration_sec", "监控时长 (s)", ".0f"),
    ]:
        vals = []
        for _, _, m in loaded:
            v = m.get(key_metric, "N/A")
            if isinstance(v, float):
                vals.append(f"{v:{fmt}}")
            else:
                vals.append(str(v))
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    # 结论
    lines += [
        "",
        "## 5. 分析结论",
        "",
    ]

    # 找到最佳准确率
    best_acc = max(loaded, key=lambda x: x[2].get("overall_accuracy", 0))
    best_speed = max(loaded, key=lambda x: x[2].get("tokens_per_sec", 0))
    lowest_vram = min(loaded, key=lambda x: x[2].get("peak_vram_mb", float("inf")))

    lines.append(f"- **最佳准确率**: {best_acc[1]} ({best_acc[2].get('overall_accuracy', 0):.2%})")
    lines.append(f"- **最快推理**: {best_speed[1]} ({best_speed[2].get('tokens_per_sec', 0):.1f} tokens/s)")
    lines.append(f"- **最低显存**: {lowest_vram[1]} ({lowest_vram[2].get('peak_vram_mb', 0):.0f} MB)")

    # 量化对比
    if n >= 2:
        bf16 = next((m for k, _, m in loaded if "bf16" in k), None)
        int4 = next((m for k, _, m in loaded if "int4" in k or "awq" in k.lower()), None)
        gguf = next((m for k, _, m in loaded if "gguf" in k), None)

        if bf16 and int4:
            acc_drop = bf16.get("overall_accuracy", 0) - int4.get("overall_accuracy", 0)
            vram_save = bf16.get("peak_vram_mb", 0) - int4.get("peak_vram_mb", 0)
            speed_boost = int4.get("tokens_per_sec", 0) - bf16.get("tokens_per_sec", 0)
            lines.append(f"\n### bf16 → AWQ-Int4 量化效果")
            lines.append(f"- 准确率变化: {acc_drop:+.2%}")
            lines.append(f"- 显存节省: {vram_save:.0f} MB ({vram_save/bf16.get('peak_vram_mb',1)*100:.1f}%)")
            lines.append(f"- 推理加速: {speed_boost:+.1f} tokens/s")

        if gguf:
            lines.append(f"\n### GGUF Q4_K_M 量化效果")
            if bf16:
                lines.append(f"- VS bf16 准确率差: {bf16.get('overall_accuracy',0) - gguf.get('overall_accuracy',0):+.2%}")
                lines.append(f"- VS bf16 显存差: {bf16.get('peak_vram_mb',0) - gguf.get('peak_vram_mb',0):.0f} MB")

    lines += [
        "",
        "---",
        "",
        f"*报告由 04_generate_report.py 自动生成，基于 results/ 下的评测 JSON 文件*",
    ]

    # 写入
    output_path = results_dir / "eval_summary.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n[OK] 汇总报告已保存: {output_path}")


if __name__ == "__main__":
    main()
