"""
GPU 资源监控工具：通过 nvidia-smi 记录 VRAM 占用和 GPU 利用率。

支持:
- 上下文管理器: with ResourceMonitor() as monitor: ...
- 后台轮询: start() / stop()
- 峰值/均值统计
"""

import subprocess
import threading
import time


class ResourceMonitor:
    """GPU 资源监控器，定时采样 nvidia-smi 数据。"""

    def __init__(self, interval: float = 1.0, gpu_index: int = 0):
        """
        Args:
            interval: 采样间隔（秒）
            gpu_index: GPU 索引（默认0）
        """
        self.interval = interval
        self.gpu_index = gpu_index
        self._thread: threading.Thread | None = None
        self._running = False
        self._lock = threading.Lock()

        # 统计数据
        self.samples: list[dict] = []
        self.peak_vram_mb: float = 0.0
        self.avg_vram_mb: float = 0.0
        self.peak_util: float = 0.0
        self.avg_util: float = 0.0
        self.start_time: float = 0.0
        self.end_time: float = 0.0

    def _sample(self) -> dict | None:
        """单次采样 GPU 数据。"""
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                    f"--id={self.gpu_index}",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0 or not result.stdout.strip():
                return None
            parts = result.stdout.strip().split(",")
            if len(parts) >= 3:
                return {
                    "vram_used_mb": float(parts[0].strip()),
                    "vram_total_mb": float(parts[1].strip()),
                    "gpu_util_pct": float(parts[2].strip()),
                    "timestamp": time.time(),
                }
        except Exception:
            pass
        return None

    def _poll_loop(self):
        """后台轮询线程。"""
        while self._running:
            sample = self._sample()
            if sample:
                with self._lock:
                    self.samples.append(sample)
            time.sleep(self.interval)

    def start(self):
        """开始后台监控。"""
        self._running = True
        self.start_time = time.time()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """停止监控并计算统计指标。"""
        self._running = False
        self.end_time = time.time()
        if self._thread:
            self._thread.join(timeout=5)

        with self._lock:
            if not self.samples:
                return
            vrams = [s["vram_used_mb"] for s in self.samples]
            utils = [s["gpu_util_pct"] for s in self.samples]
            self.peak_vram_mb = max(vrams)
            self.avg_vram_mb = sum(vrams) / len(vrams)
            self.peak_util = max(utils)
            self.avg_util = sum(utils) / len(utils)

    def get_baseline(self) -> dict | None:
        """获取一次当前 GPU 状态的快照（不启动轮询）。"""
        return self._sample()

    def summary(self) -> dict:
        """返回监控摘要。"""
        duration = self.end_time - self.start_time if self.end_time > 0 else 0
        return {
            "duration_sec": round(duration, 1),
            "num_samples": len(self.samples),
            "peak_vram_mb": round(self.peak_vram_mb, 1),
            "avg_vram_mb": round(self.avg_vram_mb, 1),
            "peak_gpu_util_pct": round(self.peak_util, 1),
            "avg_gpu_util_pct": round(self.avg_util, 1),
        }

    # ── 上下文管理器 ──
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False
