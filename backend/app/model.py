"""Model loading and tokenization utilities.

CPU-only by design: the demo deploys on a free HF Space. GPT-2 small is the
default; anything with the GPT-2 block layout (`transformer.h[i]`) works.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_TOKENS = 64  # hard cap: attention payloads are O(layers * heads * L^2)


@dataclass
class ModelBundle:
    name: str
    tokenizer: object
    model: torch.nn.Module

    @property
    def n_layers(self) -> int:
        return self.model.config.n_layer

    @property
    def n_heads(self) -> int:
        return self.model.config.n_head

    def encode(self, text: str) -> tuple[torch.Tensor, list[str]]:
        """Returns (input_ids [1, L], per-position token strings). Raises on over-length."""
        ids = self.tokenizer(text, return_tensors="pt")["input_ids"]
        if ids.shape[1] > MAX_TOKENS:
            raise ValueError(f"prompt is {ids.shape[1]} tokens; max {MAX_TOKENS}")
        if ids.shape[1] == 0:
            raise ValueError("empty prompt")
        tokens = [self.tokenizer.decode([t]) for t in ids[0].tolist()]
        return ids, tokens


_bundle: ModelBundle | None = None


def get_bundle(name: str = "gpt2") -> ModelBundle:
    global _bundle
    if _bundle is None or _bundle.name != name:
        tokenizer = AutoTokenizer.from_pretrained(name)
        # eager attention so attention probabilities are materialized
        model = AutoModelForCausalLM.from_pretrained(
            name, attn_implementation="eager"
        ).eval()
        _bundle = ModelBundle(name=name, tokenizer=tokenizer, model=model)
    return _bundle
