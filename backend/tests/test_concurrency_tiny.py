"""Concurrent requests must not see each other's hooks (tiny random GPT-2, no downloads)."""
import threading

import torch
from fastapi.testclient import TestClient
from transformers import GPT2Config, GPT2LMHeadModel

import app.main as main
from app.model import ModelBundle
from test_plumbing_tiny import CharTokenizer


def _bundle():
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=256, n_positions=64, n_embd=32, n_layer=3, n_head=4)).eval()
    model.config._attn_implementation = "eager"
    return ModelBundle(name="tiny", tokenizer=CharTokenizer(), model=model)


def test_lens_is_unaffected_by_concurrent_patching(monkeypatch):
    b = _bundle()
    monkeypatch.setattr(main, "get_bundle", lambda: b)
    client = TestClient(main.app)
    expected = client.post("/api/logit_lens", json={"text": "hello world"}).json()
    lens, errors = [], []

    def lens_worker():
        for _ in range(15):
            lens.append(client.post("/api/logit_lens", json={"text": "hello world"}).json())

    def patch_worker():
        for _ in range(15):
            r = client.post("/api/patch", json={"source_text": "abcdefghijk", "target_text": "hello world",
                                                "layer_start": 0, "layer_end": 2, "pos_start": 0, "pos_end": 11})
            if r.status_code != 200:
                errors.append(r.text)

    threads = [threading.Thread(target=lens_worker), threading.Thread(target=patch_worker),
               threading.Thread(target=patch_worker)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert all(r == expected for r in lens)


def test_overlong_text_rejected():
    client = TestClient(main.app)
    assert client.post("/api/logit_lens", json={"text": "x" * 5000}).status_code == 422
