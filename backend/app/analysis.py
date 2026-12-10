"""The three analyses behind the three UI views. Pure functions over a
ModelBundle; FastAPI layer does validation/serialization only."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from app.hooks import ResidualCapture, ResidualPatch
from app.model import ModelBundle

TOP_K = 5


@torch.inference_mode()
def logit_lens(bundle: ModelBundle, text: str) -> dict:
    """Project every layer's residual stream through the final LayerNorm and
    unembedding. Shows where in depth the model 'decides' each next token."""
    ids, tokens = bundle.encode(text)
    with ResidualCapture(bundle.model) as cap:
        bundle.model(ids)

    ln_f = bundle.model.transformer.ln_f
    unembed = bundle.model.lm_head

    layers_out = []
    for layer_idx, resid in enumerate(cap.residuals):
        logits = unembed(ln_f(resid))[0]          # [L, vocab]
        probs = F.softmax(logits.float(), dim=-1)
        top = probs.topk(TOP_K, dim=-1)
        positions = []
        for p in range(len(tokens)):
            positions.append({
                "top_tokens": [bundle.tokenizer.decode([t]) for t in top.indices[p].tolist()],
                "top_probs": [round(x, 4) for x in top.values[p].tolist()],
            })
        layers_out.append({"layer": layer_idx, "positions": positions})

    return {"tokens": tokens, "layers": layers_out}


@torch.inference_mode()
def attention(bundle: ModelBundle, text: str, layer: int) -> dict:
    """Attention probabilities for every head of one layer: [heads][L][L]."""
    if not 0 <= layer < bundle.n_layers:
        raise ValueError(f"layer must be in [0, {bundle.n_layers})")
    ids, tokens = bundle.encode(text)
    out = bundle.model(ids, output_attentions=True)
    attn = out.attentions[layer][0]  # [heads, L, L]
    return {
        "tokens": tokens,
        "layer": layer,
        "n_layers": bundle.n_layers,
        "n_heads": bundle.n_heads,
        "heads": [[[round(v, 4) for v in row] for row in head.tolist()] for head in attn],
    }


@torch.inference_mode()
def patch(bundle: ModelBundle, source_text: str, target_text: str,
          layer_start: int, layer_end: int, pos_start: int, pos_end: int) -> dict:
    """Activation patching on the residual stream.

    Runs source, caches residuals; runs target clean and target-with-patch;
    reports next-token prediction (last position) before/after plus the KL
    divergence between the two distributions — i.e. how much the patched
    activations causally moved the output.
    """
    src_ids, src_tokens = bundle.encode(source_text)
    tgt_ids, tgt_tokens = bundle.encode(target_text)
    if src_ids.shape[1] != tgt_ids.shape[1]:
        raise ValueError(
            f"prompts must have equal token counts for aligned patching "
            f"(source={src_ids.shape[1]}, target={tgt_ids.shape[1]})"
        )
    n_layers, seq_len = bundle.n_layers, src_ids.shape[1]
    if not (0 <= layer_start <= layer_end < n_layers):
        raise ValueError(f"need 0 <= layer_start <= layer_end < {n_layers}")
    if not (0 <= pos_start < pos_end <= seq_len):
        raise ValueError(f"need 0 <= pos_start < pos_end <= {seq_len}")

    with ResidualCapture(bundle.model) as cap:
        bundle.model(src_ids)

    clean_logits = bundle.model(tgt_ids).logits[0, -1]
    with ResidualPatch(bundle.model, cap.residuals, layer_start, layer_end,
                       pos_start, pos_end):
        patched_logits = bundle.model(tgt_ids).logits[0, -1]

    clean_lp = F.log_softmax(clean_logits.float(), dim=-1)
    patched_lp = F.log_softmax(patched_logits.float(), dim=-1)
    kl = F.kl_div(clean_lp, patched_lp, log_target=True, reduction="sum").item()

    def top(logprobs: torch.Tensor) -> list[dict]:
        t = logprobs.exp().topk(TOP_K)
        return [{"token": bundle.tokenizer.decode([i]), "prob": round(p, 4)}
                for i, p in zip(t.indices.tolist(), t.values.tolist())]

    return {
        "source_tokens": src_tokens,
        "target_tokens": tgt_tokens,
        "clean_top": top(clean_lp),
        "patched_top": top(patched_lp),
        "kl_patched_vs_clean": round(kl, 4),
    }
