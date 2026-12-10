"""Sanity gates against known GPT-2 behavior. Downloads gpt2 (~500MB) once."""
import pytest
import torch

from app import analysis
from app.model import get_bundle


@pytest.fixture(scope="module")
def bundle():
    return get_bundle("gpt2")


def test_logit_lens_final_layer_matches_model_output(bundle):
    """The lens at the last layer IS the model's real distribution — if these
    disagree, the hook captured the wrong tensor."""
    text = "The Eiffel Tower is in"
    result = analysis.logit_lens(bundle, text)

    ids, _ = bundle.encode(text)
    with torch.inference_mode():
        logits = bundle.model(ids).logits[0, -1]
    true_top = bundle.tokenizer.decode([int(logits.argmax())])

    last_layer = result["layers"][-1]
    lens_top = last_layer["positions"][-1]["top_tokens"][0]
    assert lens_top == true_top
    assert len(result["layers"]) == bundle.n_layers


def test_logit_lens_predicts_paris(bundle):
    # "...is in" alone continues with " the" on GPT-2 small; "the city of" pins
    # the slot to a city name. Top-5 rather than top-1 because GPT-2 small is
    # weak at factual recall and the exact ranking is not the point here.
    result = analysis.logit_lens(bundle, "The Eiffel Tower is in the city of")
    final = result["layers"][-1]["positions"][-1]["top_tokens"]
    assert "Paris" in [t.strip() for t in final]


def test_attention_rows_sum_to_one(bundle):
    result = analysis.attention(bundle, "The cat sat on the mat", layer=0)
    for head in result["heads"]:
        for i, row in enumerate(head):
            # causal: row i attends over positions 0..i and sums to ~1
            assert abs(sum(row[: i + 1]) - 1.0) < 1e-2
            assert all(v == 0 or v < 1e-3 for v in row[i + 1:])


def test_attention_layer_out_of_range(bundle):
    with pytest.raises(ValueError):
        analysis.attention(bundle, "hello", layer=999)


def test_patch_identity_is_noop(bundle):
    """Patching a prompt with activations from the SAME prompt must not change
    the output — the strongest cheap correctness check for the hook plumbing."""
    text = "The quick brown fox"
    ids, tokens = bundle.encode(text)
    result = analysis.patch(bundle, text, text, 0, bundle.n_layers - 1, 0, len(tokens))
    assert result["kl_patched_vs_clean"] < 1e-4
    assert result["clean_top"][0]["token"] == result["patched_top"][0]["token"]


def test_patch_moves_the_output(bundle):
    """Patching 'Rome' activations into a 'Paris' prompt should visibly move
    the next-token distribution."""
    src = "The capital of Italy is"
    tgt = "The capital of France is"
    n = bundle.n_layers
    ids, tokens = bundle.encode(tgt)
    result = analysis.patch(bundle, src, tgt, 0, n - 1, 0, len(tokens))
    assert result["kl_patched_vs_clean"] > 0.1
    assert result["patched_top"][0]["token"].strip() == "Rome"


def test_patch_rejects_length_mismatch(bundle):
    with pytest.raises(ValueError):
        analysis.patch(bundle, "one two three", "a much longer prompt here", 0, 0, 0, 1)
