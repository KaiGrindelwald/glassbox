from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import analysis
from app.model import get_bundle

app = FastAPI(title="glassbox", description="Transformer interpretability workbench")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


MAX_CHARS = 2000  # tokenization runs before the 64-token cap, so bound the raw text too


class PromptRequest(BaseModel):
    text: str = Field(max_length=MAX_CHARS)


class AttentionRequest(BaseModel):
    text: str = Field(max_length=MAX_CHARS)
    layer: int = 0


class PatchRequest(BaseModel):
    source_text: str = Field(max_length=MAX_CHARS)
    target_text: str = Field(max_length=MAX_CHARS)
    layer_start: int
    layer_end: int
    pos_start: int
    pos_end: int


# Hooks are registered on the one shared model, and FastAPI runs sync endpoints in a
# thread pool. Without this lock a logit-lens request overlapping a patch request
# would run with the patch hooks live and return wrong numbers. The work is
# CPU-bound on a single model anyway, so serialising costs no throughput.
_model_lock = threading.Lock()


def _run(fn, *args):
    try:
        with _model_lock:
            return fn(get_bundle(), *args)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/info")
def info() -> dict:
    b = get_bundle()
    return {"model": b.name, "n_layers": b.n_layers, "n_heads": b.n_heads}


@app.post("/api/logit_lens")
def logit_lens(body: PromptRequest) -> dict:
    return _run(analysis.logit_lens, body.text)


@app.post("/api/attention")
def attention(body: AttentionRequest) -> dict:
    return _run(analysis.attention, body.text, body.layer)


@app.post("/api/patch")
def patch(body: PatchRequest) -> dict:
    return _run(analysis.patch, body.source_text, body.target_text,
                body.layer_start, body.layer_end, body.pos_start, body.pos_end)


# Serve the built frontend when it exists (single-container deploy on HF Spaces).
_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")
