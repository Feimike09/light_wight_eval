#!/usr/bin/env python3
"""从完整 ElecBench 数据集中按难度分层等距抽取 20 条 demo 数据 + 对应图片。

用法（本地运行一次）:
    python extract_demo.py

产出:
    demo_20.csv    -- 20条demo数据（固定测试集）
    images/        -- 对应图片
"""

import csv
import os
import shutil
from pathlib import Path
from collections import defaultdict

# === 配置 ===
SRC_CSV = r"d:\大论文资料\appendix\project\datasets\ElecBench\elecbench_choices.csv"
SRC_IMAGES = r"d:\大论文资料\appendix\project\datasets\ElecBench\images"
DST_DIR = Path(__file__).parent
DST_CSV = DST_DIR / "demo_20.csv"
DST_IMAGES = DST_DIR / "images"

HEADER = ["index", "imagepath", "answer", "category", "Hint", "Question", "Choices", "difficult"]


def extract_demo(num_samples: int = 20):
    # 1) 用 csv.reader 读取（正确处理 embedded newlines）
    rows_by_diff = defaultdict(list)
    total = 0
    with open(SRC_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        print(f"[INFO] Header: {header}")

        for row in reader:
            if len(row) < 13:
                continue  # 跳过不完整行
            # 列映射: 0=idx, 1=imagepath, 2=answer, 3=category, 4=Hint, 5=Question, 6=Choices, 12=difficult
            idx = row[0].strip()
            ans = row[2].strip()
            if not idx or not ans:
                continue  # 跳过空行
            diff = row[12].strip() if len(row) > 12 else "unknown"
            if not diff:
                diff = "unknown"
            rows_by_diff[diff].append(row)
            total += 1

    print(f"[INFO] 有效行数: {total}")
    for diff in ["easy", "medium", "hard", "unknown"]:
        if diff in rows_by_diff:
            print(f"  {diff}: {len(rows_by_diff[diff])} 条")

    # 2) 按难度等距抽取
    all_selected = []
    # 按比例分配: easy:medium:hard ≈ 8:8:4
    allocation = {"easy": 8, "medium": 8, "hard": 4}

    for diff, n in allocation.items():
        group = rows_by_diff.get(diff, [])
        if not group:
            # 从 unknown 或其他补充
            continue
        step = max(1, len(group) // n)
        for i in range(n):
            idx = min(i * step, len(group) - 1)
            all_selected.append(group[idx])

    # 截断到 num_samples
    all_selected = all_selected[:num_samples]
    print(f"[INFO] 抽取: {len(all_selected)} 条")

    # 统计
    cats = {}
    diffs = {}
    for r in all_selected:
        cats[r[3]] = cats.get(r[3], 0) + 1
        d = r[12].strip() if len(r) > 12 else "?"
        diffs[d] = diffs.get(d, 0) + 1
    print(f"  类别: {cats}")
    print(f"  难度: {diffs}")

    # 3) 写入 demo_20.csv（只有8列，干净格式）
    with open(str(DST_CSV), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for r in all_selected:
            # 只输出8列: index, imagepath, answer, category, Hint, Question, Choices, difficult
            clean = [r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[12] if len(r) > 12 else ""]
            writer.writerow(clean)
    print(f"[INFO] 已写入: {DST_CSV}")

    # 4) 拷贝图片
    os.makedirs(str(DST_IMAGES), exist_ok=True)
    # 清理旧图
    for old in DST_IMAGES.iterdir():
        if old.suffix in (".jpg", ".png"):
            old.unlink()

    copied, missing = 0, 0
    for r in all_selected:
        img_name = Path(r[1]).name
        src = os.path.join(SRC_IMAGES, img_name)
        dst = str(DST_IMAGES / img_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            copied += 1
        else:
            print(f"[WARN] 图片缺失: {img_name}")
            missing += 1

    print(f"[INFO] 图片: {copied} OK / {missing} 缺失")
    print("[DONE] 抽取完成!")


if __name__ == "__main__":
    extract_demo(20)
