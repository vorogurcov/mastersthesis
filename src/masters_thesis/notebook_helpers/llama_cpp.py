"""Patch llama.cpp tokenizer conversion for ruGPT-3 / GPT-2 tokenizers."""

from __future__ import annotations

import json
from pathlib import Path

LLAMA_CPP_DIR = Path("/content/llama.cpp")
RUGPT3_CHKHSH = "6af741926fc734a2f14336f72b696c7154611be519447976ff95930fdc0fa6f4"
DEFAULT_PRE_TOKENIZER = "gpt-2"
_RUGPT3_REF = "ai-forever/rugpt3medium_based_on_gpt2 (transformers 5.x)"


def patch_llama_cpp_tokenizer(
    llama_cpp_dir: str | Path = LLAMA_CPP_DIR,
    *,
    chkhsh: str = RUGPT3_CHKHSH,
    pre_tokenizer: str = DEFAULT_PRE_TOKENIZER,
    ref: str = _RUGPT3_REF,
    gguf_dir: str | Path | None = None,
) -> Path:
    """Add a tokenizer hash to llama.cpp ``get_vocab_base_pre()``.

    llama.cpp does not recognise the chkhsh of ruGPT-3 saved by transformers
    5.x (``ai-forever/rugpt3medium_based_on_gpt2``), although its
    pre-tokenizer is plain GPT-2 ByteLevel.  The patch maps that hash to
    ``tokenizer.ggml.pre = "gpt-2"`` by default.  Repeated calls are
    idempotent.  If ``gguf_dir`` is passed, the output directory is created.
    """

    base_py = Path(llama_cpp_dir) / "conversion" / "base.py"
    if not base_py.exists():
        fallback = LLAMA_CPP_DIR / "conversion" / "base.py"
        if fallback.exists():
            base_py = fallback
    assert base_py.exists(), (
        f"Не найден {base_py}: сначала выполни ячейку с git clone"
    )

    src = base_py.read_text(encoding="utf-8")
    if chkhsh in src:
        print(f"{base_py} уже содержит нужный хеш")
    else:
        marker = "        res = None\n"
        assert src.count(marker) == 1, (
            "Изменился conversion/base.py: не найден маркер res = None"
        )
        ref_line = ref.replace("\n", " ")
        patch = (
            f"        if chkhsh == {json.dumps(chkhsh)}:\n"
            f"            # ref: {ref_line}\n"
            f"            res = {json.dumps(pre_tokenizer)}\n"
        )
        base_py.write_text(src.replace(marker, marker + patch, 1), encoding="utf-8")
        print(f"Пропатчен {base_py}: {chkhsh} -> {pre_tokenizer}")

    if gguf_dir is not None:
        out_dir = Path(gguf_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        print("Каталог для GGUF готов:", out_dir)
    return base_py
