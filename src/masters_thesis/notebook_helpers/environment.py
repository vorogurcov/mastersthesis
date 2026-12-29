"""Collect environment details and verify dependency pins."""

from __future__ import annotations

import importlib.metadata as md
import sys
import tomllib
from pathlib import Path
from typing import Any


def _default_repo_root() -> Path:
    # src/masters_thesis/notebook_helpers/environment.py -> repository root
    return Path(__file__).resolve().parents[3]


def collect_environment(repo_root: Path | None = None) -> dict[str, Any]:
    """Return Python, library, CUDA and pyproject dependency information."""

    import torch
    import transformers

    repo_root = _default_repo_root() if repo_root is None else Path(repo_root)

    cuda_available = torch.cuda.is_available()
    gpu = None
    if cuda_available:
        device = torch.cuda.get_device_properties(0)
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "compute_capability": torch.cuda.get_device_capability(0),
            "vram_gb": device.total_memory / 1024**3,
            "arch_list": torch.cuda.get_arch_list(),
        }

    pins = tomllib.loads(
        (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["dependencies"]
    dependencies = []
    for pin in pins:
        name, _, expected = pin.partition("==")
        try:
            installed = md.version(name)
        except md.PackageNotFoundError:
            installed = None
        dependencies.append(
            {"name": name, "installed": installed, "expected": expected}
        )

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu": gpu,
        "dependencies": dependencies,
    }


def print_environment_stats(repo_root: Path | None = None) -> dict[str, Any]:
    """Print the environment report and compare installed packages with pins."""

    stats = collect_environment(repo_root)

    print("Python:", stats["python"])
    print("PyTorch:", stats["torch"])
    print("Transformers:", stats["transformers"])
    print("CUDA available:", stats["cuda_available"])
    print("CUDA version:", stats["cuda_version"])

    gpu = stats["gpu"]
    if gpu is not None:
        print("GPU:", gpu["name"])
        print("Compute capability:", gpu["compute_capability"])
        print("VRAM:", gpu["vram_gb"])
        print("Supported architectures:", gpu["arch_list"])

    # Only report pins from pyproject.toml; do not install anything.
    print()
    for dependency in stats["dependencies"]:
        installed = dependency["installed"]
        expected = dependency["expected"]
        status = "ok " if installed == expected else "!!!"
        print(
            f"{status} {dependency['name']:<14} {installed or '-':<10} "
            f"(pyproject: {expected})"
        )
    return stats
