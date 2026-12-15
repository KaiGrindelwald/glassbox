---
title: glassbox
emoji: 🔬
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# glassbox

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

An interactive transformer interpretability workbench: **logit lens**,
**attention maps**, and — the part most public demos don't have — **causal
activation patching** with a UI. FastAPI + PyTorch backend, React frontend,
CPU-only so it deploys on a free Hugging Face Space.


## The three views

1. **Logit lens** — every layer's residual stream decoded through the final
   LayerNorm + unembedding. You watch "The Eiffel Tower is in the city of" 
   resolve to " Paris" somewhere in the middle layers.
2. **Attention** — per-head attention probability heatmaps for any layer. The
   default prompt is the classic IOI sentence; go find the name-mover heads.
3. **Activation patching** — run prompt A ("The capital of Italy is"), cache
   its residual stream, replay prompt B ("The capital of France is") with a
   chosen (layer-range × token-span) window overwritten by A's activations,
   and see the output distribution move (top-k before/after + KL). This is the
   causal localization primitive behind much of mechanistic interpretability,
   as a click instead of a script.

The hook machinery ([backend/app/hooks.py](backend/app/hooks.py)) is written
directly against PyTorch `register_forward_hook` — no TransformerLens —
because knowing exactly which tensor gets captured and replaced is the point.

## Run locally

```bash
# backend
cd backend
pip install -e ".[dev]"
pytest                       # downloads gpt2 (~500MB) on first run
uvicorn app.main:app --port 8000

# frontend (second terminal)
cd frontend
npm install
npm run dev                  # http://localhost:5173, proxies /api to :8000
```

## Deploy (Hugging Face Spaces, Docker SDK)

Create a Space with the Docker SDK, push this repo to it, done — the
[Dockerfile](Dockerfile) builds the frontend, installs CPU torch, and bakes
the gpt2 weights into the image so cold starts don't download anything.

## Correctness

`backend/tests/test_plumbing_tiny.py` runs the model-agnostic checks below on a tiny random GPT-2 with no downloads; `test_analysis.py` repeats them on real GPT-2 small and adds the behavioural ones. CI runs both, plus the frontend build:
- lens at the final layer must equal the model's actual output distribution;
- attention rows must be causal and sum to 1;
- patching a prompt with itself must be a no-op (KL ≈ 0);
- patching "Italy" into "France" must flip the prediction to " Rome".

## Scope

GPT-2-small by default (any GPT-2-layout checkpoint works via
`app/model.py`). Prompts capped at 64 tokens because attention payloads are
O(layers·heads·L²). Deliberately three views — this is a workbench, not a
platform.
