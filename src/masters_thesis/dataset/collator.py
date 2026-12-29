"""Causal-LM data collator that masks padding by attention mask."""

from __future__ import annotations

from transformers import DataCollatorForLanguageModeling


class CausalLMCollator(DataCollatorForLanguageModeling):
    """Mask padding by ``attention_mask`` rather than ``pad_token_id``.

    ``pad_token == eos_token``, so the standard
    ``DataCollatorForLanguageModeling`` would mask the real terminal EOS in
    the labels.
    """

    def __call__(self, examples):
        batch = super().__call__(examples)
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch
