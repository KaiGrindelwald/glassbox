from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import analysis
from app.model import get_bundle

app = FastAPI(title="glassbox", description="Transformer interpretability workbench")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


class PromptRequest(BaseModel):
    text: str


class AttentionRequest(BaseModel):
    text: str
    layer: int = 0


class PatchRequest(BaseModel):
    source_text: str
    target_text: str
    layer_start: int
    layer_end: int
    pos_start: int
    pos_end: int


def _run(fn, *args):
    try:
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
