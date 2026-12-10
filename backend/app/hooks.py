"""Forward-hook machinery — written directly against nn.Module hooks rather
than TransformerLens, both to keep the dependency surface tiny and because
knowing exactly where activations are captured/replaced is the point of the
project.

Two primitives:
  ResidualCapture — records each block's output hidden state (the residual
                    stream after block i).
  ResidualPatch   — during a run on prompt B, overwrites block i's output at a
                    token span with activations captured from prompt A.
                    This is activation patching on the residual stream.
"""
from __future__ import annotations

import torch


def _block_output_hidden(output):
    """GPT-2 blocks return tuple(hidden, ...) — normalize to the hidden tensor."""
    return output[0] if isinstance(output, tuple) else output


def _replace_block_output(output, new_hidden):
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    return new_hidden


class ResidualCapture:
    """Context manager: captures residual stream after every block.

    with ResidualCapture(model) as cap:
        out = model(ids)
    cap.residuals  # list[n_layers] of [1, L, hidden]
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.residuals: list[torch.Tensor] = []
        self._handles: list = []

    def __enter__(self) -> "ResidualCapture":
        def make_hook(idx: int):
            def hook(module, inputs, output):
                hidden = _block_output_hidden(output)
                # insertion order == execution order == layer order
                self.residuals.append(hidden.detach().clone())
            return hook

        for i, block in enumerate(self.model.transformer.h):
            self._handles.append(block.register_forward_hook(make_hook(i)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()


class ResidualPatch:
    """Context manager: patches block outputs [layer_start..layer_end] at token
    positions [pos_start..pos_end) with source activations.

    source_residuals must come from a ResidualCapture run on a prompt with the
    SAME token length (enforced by the API layer).
    """

    def __init__(self, model: torch.nn.Module, source_residuals: list[torch.Tensor],
                 layer_start: int, layer_end: int, pos_start: int, pos_end: int) -> None:
        self.model = model
        self.source = source_residuals
        self.layer_start, self.layer_end = layer_start, layer_end
        self.pos_start, self.pos_end = pos_start, pos_end
        self._handles: list = []

    def __enter__(self) -> "ResidualPatch":
        def make_hook(idx: int):
            def hook(module, inputs, output):
                hidden = _block_output_hidden(output).clone()
                hidden[:, self.pos_start:self.pos_end, :] = \
                    self.source[idx][:, self.pos_start:self.pos_end, :]
                return _replace_block_output(output, hidden)
            return hook

        for i, block in enumerate(self.model.transformer.h):
            if self.layer_start <= i <= self.layer_end:
                self._handles.append(block.register_forward_hook(make_hook(i)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
