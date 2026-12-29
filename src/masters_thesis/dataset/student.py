"""Tokenized student dataset for causal language modelling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from torch.utils.data import Dataset


class StudentDataset(Dataset):
    """CSV with students -> tokenized examples for a causal LM."""

    def __init__(
        self,
        csv_path: str | Path,
        tokenizer: Any,
        max_length: int | None = None,
    ) -> None:
        df = pd.read_csv(csv_path)

        self.student_ids = df["student_id"].tolist()
        self.texts = df["text"].tolist()
        self.tokenizer = tokenizer

        model_max_length = getattr(tokenizer, "model_max_length", 1024)
        if not model_max_length or model_max_length > 10_000:
            model_max_length = 1024
        self.max_length = max_length or model_max_length

        # Tokenize all texts at once (batched); __getitem__ returns ready data.
        # max_length - 1 leaves room for the trailing EOS token.
        encodings = self.tokenizer(
            self.texts,
            truncation=True,
            max_length=self.max_length - 1,
            return_attention_mask=True,
        )
        self.input_ids = encodings["input_ids"]
        self.attention_masks = encodings["attention_mask"]

        # EOS teaches the model to stop after the terminal <|dt_*|>.
        eos_id = self.tokenizer.eos_token_id
        assert eos_id is not None, "У токенизатора не задан eos_token_id"
        for ids, mask in zip(self.input_ids, self.attention_masks):
            if not ids or ids[-1] != eos_id:
                ids.append(eos_id)
                mask.append(1)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_masks[idx],
        }
