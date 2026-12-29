"""Helpers used by the training and model-testing notebooks.

The package exports its names lazily so importing it during repository
bootstrap does not pull in heavy dependencies such as ``torch`` or
``transformers`` before the notebook has configured them.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ProgressCallback": "masters_thesis.notebook_helpers.callbacks",
    "collect_environment": "masters_thesis.notebook_helpers.environment",
    "print_environment_stats": "masters_thesis.notebook_helpers.environment",
    "patch_llama_cpp_tokenizer": "masters_thesis.notebook_helpers.llama_cpp",
    "unassign_colab_kernel": "masters_thesis.notebook_helpers.colab",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
