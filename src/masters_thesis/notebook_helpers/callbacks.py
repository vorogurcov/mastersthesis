"""Trainer callbacks that show training progress and resource usage."""

from __future__ import annotations

import os
import shutil
import subprocess
import time

from transformers import TrainerCallback

try:
    import psutil
except ImportError:
    psutil = None

try:
    import torch
except ImportError:
    torch = None


_NVIDIA_SMI = shutil.which("nvidia-smi")


def _gpu_status() -> str | None:
    """GPU utilisation and memory; ``None`` when CUDA is unavailable."""

    if torch is None or not torch.cuda.is_available():
        return None

    idx = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(idx).total_memory
    alloc = torch.cuda.memory_allocated(idx)
    reserved = torch.cuda.memory_reserved(idx)

    parts = []
    if _NVIDIA_SMI:
        try:
            out = subprocess.run(
                [
                    _NVIDIA_SMI,
                    "-i",
                    str(idx),
                    "--query-gpu=utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=True,
            ).stdout.strip()
            util, temp, power = (x.strip() for x in out.split(",")[:3])
            parts.append(f"GPU {util}%")
            parts.append(f"{temp}°C")
            parts.append(f"{power} W")
        except (subprocess.SubprocessError, ValueError):
            pass
    parts.append(
        f"VRAM {reserved / 2**30:.2f}/{total / 2**30:.1f} GiB "
        f"(alloc {alloc / 2**30:.2f})"
    )
    return " | ".join(parts)


def _resource_status() -> str:
    """One line with current CPU, RAM and GPU load."""

    parts = []

    if psutil is not None:
        parts.append(
            f"CPU {psutil.cpu_percent(interval=0.1):4.1f}% "
            f"({psutil.cpu_count()} ядер)"
        )
        vm = psutil.virtual_memory()
        parts.append(
            f"RAM {vm.used / 2**30:.1f}/{vm.total / 2**30:.1f} GiB "
            f"({vm.percent:.0f}%)"
        )
    else:
        try:
            load = os.getloadavg()[0]
            cores = os.cpu_count() or 1
            parts.append(
                f"CPU load {load:.2f} ({load / cores:.0%} от {cores} ядер)"
            )
        except OSError:
            pass
        try:
            meminfo = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    key, _, value = line.partition(":")
                    meminfo[key] = int(value.split()[0]) * 1024
            used = meminfo["MemTotal"] - meminfo["MemAvailable"]
            parts.append(
                f"RAM {used / 2**30:.1f}/{meminfo['MemTotal'] / 2**30:.1f} GiB "
                f"({used / meminfo['MemTotal']:.0%})"
            )
        except (OSError, KeyError, ValueError):
            pass

    gpu = _gpu_status()
    if gpu:
        parts.append(gpu)
    return " | ".join(parts)


def _print_resources(prefix: str = "") -> None:
    """Print resource usage without ever failing the training loop."""

    try:
        line = _resource_status()
    except Exception as exc:  # monitoring must not break training
        line = f"ресурсы недоступны: {exc}"
    if line:
        print(f"{prefix}{line}")


class ProgressCallback(TrainerCallback):
    """Print step, epoch, loss, timing, ETA and CPU/RAM/GPU load."""

    def on_train_begin(self, args, state, control, **kwargs):
        self._start = time.time()
        print(f"Старт: {state.max_steps} шагов, {args.num_train_epochs:g} эпох(и)")
        _print_resources("  ")

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if not state.is_local_process_zero:
            return
        train_loss = logs.get("loss", logs.get("train_loss"))
        eval_loss = logs.get("eval_loss")
        if train_loss is None and eval_loss is None:
            return

        done = state.global_step / max(state.max_steps, 1)
        elapsed = time.time() - self._start
        eta = elapsed * (1 - done) / done if 0 < done < 1 else 0.0

        parts = [
            f"шаг {state.global_step}/{state.max_steps} ({done:5.1%})",
            f"эпоха {state.epoch:.2f}",
        ]
        if train_loss is not None:
            parts.append(f"train_loss {train_loss:.4f}")
        if eval_loss is not None:
            parts.append(f"eval_loss {eval_loss:.4f}")
        parts.extend(
            [f"прошло {elapsed / 60:5.1f} мин", f"осталось ~{eta / 60:5.1f} мин"]
        )

        print(" | ".join(parts))
        _print_resources("    ")

    def on_epoch_end(self, args, state, control, **kwargs):
        if state.is_local_process_zero:
            print(
                f"Эпоха {state.epoch:.0f} завершена, суммарно "
                f"{(time.time() - self._start) / 60:.1f} мин"
            )

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_local_process_zero:
            print(
                f"Обучение закончено за {(time.time() - self._start) / 60:.1f} мин"
            )
            if torch is not None and torch.cuda.is_available():
                print(
                    f"  Пиковая VRAM: "
                    f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
                )
