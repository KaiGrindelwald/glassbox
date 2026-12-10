"""Model-agnostic plumbing checks on a tiny random GPT-2 (no downloads), so CI
can gate the hook machinery. The behaviour checks that need real weights
(Paris, Rome) stay in test_analysis.py."""
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from app import analysis
from app.model import ModelBundle


class CharTokenizer:
    def __call__(self, text, return_tensors="pt"):
        return {"input_ids": torch.tensor([[1 + ord(c) % 250 for c in text]], dtype=torch.long)}

    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)


@pytest.fixture(scope="module")
def bundle():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=256, n_positions=64, n_embd=32, n_layer=3, n_head=4)
    model = GPT2LMHeadModel(cfg).eval()
    model.config._attn_implementation = "eager"
    return ModelBundle(name="tiny-random-gpt2", tokenizer=CharTokenizer(), model=model)


def test_lens_final_layer_equals_model_output(bundle):
    text = "hello world"
    result = analysis.logit_lens(bundle, text)
    ids, _ = bundle.encode(text)
    with torch.inference_mode():
        logits = bundle.model(ids).logits[0, -1]
    assert len(result["layers"]) == bundle.n_layers
    assert result["layers"][-1]["positions"][-1]["top_tokens"][0] == bundle.tokenizer.decode([int(logits.argmax())])


def test_attention_is_causal_and_normalised(bundle):
    result = analysis.attention(bundle, "the cat sat", layer=1)
    assert len(result["heads"]) == bundle.n_heads
    for head in result["heads"]:
        for i, row in enumerate(head):
            assert abs(sum(row[: i + 1]) - 1.0) < 1e-2
            assert all(v < 1e-3 for v in row[i + 1:])


def test_attention_layer_out_of_range(bundle):
    with pytest.raises(ValueError):
        analysis.attention(bundle, "hello", layer=99)


def test_self_patch_is_noop(bundle):
    text = "abcdefgh"
    _, tokens = bundle.encode(text)
    r = analysis.patch(bundle, text, text, 0, bundle.n_layers - 1, 0, len(tokens))
    assert r["kl_patched_vs_clean"] < 1e-5


def test_patch_with_other_prompt_changes_output(bundle):
    r = analysis.patch(bundle, "zzzzzzzz", "abcdefgh", 0, bundle.n_layers - 1, 0, 8)
    assert r["kl_patched_vs_clean"] > 1e-4


def test_patch_rejects_length_mismatch(bundle):
    with pytest.raises(ValueError):
        analysis.patch(bundle, "abc", "abcdef", 0, 0, 0, 1)


def test_over_length_prompt_rejected(bundle):
    with pytest.raises(ValueError):
        bundle.encode("x" * 65)
