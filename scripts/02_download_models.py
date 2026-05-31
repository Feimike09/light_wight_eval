#!/usr/bin/env python3
"""
02_download_models.py - 从 ModelScope 下载三种模型权重到 AutoDL 数据盘。

下载到: /root/autodl-tmp/models/
模型: Qwen3-VL-8B-Instruct, Qwen3-VL-8B-Instruct-AWQ, Qwen3-VL-8B-Instruct-GGUF

参考 self-llm 项目模式，使用 snapshot_download。
"""

import os
import sys
import yaml
import shutil
import time
from pathlib import Path

from modelscope import snapshot_download


def load_config():
    """加载 models.yaml 配置。"""
    config_path = Path(__file__).parent.parent / "configs" / "models.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_disk_space(path: str, required_gb: float) -> bool:
    """检查磁盘剩余空间是否足够。"""
    stat = shutil.disk_usage(path)
    free_gb = stat.free / (1024**3)
    print(f"  磁盘剩余空间: {free_gb:.1f} GB (需要 {required_gb:.1f} GB)")
    return free_gb > required_gb


def download_model(model_name: str, model_id: str, cache_dir: str, description: str):
    """下载单个模型。"""
    print(f"\n{'='*60}")
    print(f"下载: {model_name} ({description})")
    print(f"  ModelScope ID: {model_id}")
    print(f"  目标路径: {cache_dir}")
    print(f"{'='*60}")

    # 检查是否已下载
    if os.path.exists(cache_dir) and os.listdir(cache_dir):
        print(f"  [SKIP] 模型已存在: {cache_dir}")
        return True

    # 检查磁盘空间
    parent = str(Path(cache_dir).parent)
    os.makedirs(parent, exist_ok=True)

    try:
        snapshot_download(
            model_id,
            cache_dir=cache_dir,
            revision="master",
        )
        print(f"  [OK] 下载完成: {model_name}")
        return True
    except Exception as e:
        print(f"  [ERROR] 下载失败: {e}", file=sys.stderr)
        return False


def main():
    print("=" * 60)
    print("  模型下载 - ModelScope → AutoDL 数据盘")
    print("=" * 60)

    config = load_config()
    success = True

    for key, cfg in config["models"].items():
        local_dir = cfg.get("local_dir", "")

        # 估算所需磁盘空间
        vram_est = cfg.get("vram_estimated_gb", 10)
        # 模型文件比显存占用大50%
        disk_needed = vram_est * 1.5

        if not check_disk_space(str(Path(local_dir).parent), disk_needed):
            print(f"  [ERROR] 磁盘空间不足，跳过 {key}")
            success = False
            continue

        ok = download_model(
            model_name=cfg["name"],
            model_id=cfg["model_id"],
            cache_dir=local_dir,
            description=cfg.get("description", ""),
        )
        if not ok:
            print(f"  [WARN] {key} 下载失败，将跳过后续评测")

    print(f"\n{'='*60}")
    if success:
        print("  模型下载完成!")
    else:
        print("  部分模型下载失败，请检查网络和磁盘空间")
    print("=" * 60)


if __name__ == "__main__":
    main()
