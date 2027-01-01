# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.5", "transformers>=4.44", "huggingface_hub>=0.24"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Local BGE-M3 server: dense and ColBERT multi-vectors over HTTP, without a container.

POST /embed {"texts": [...], "return_dense": bool, "return_colbert_vecs": bool}
  -> {"dense_vecs": [[...]], "colbert_vecs": [[[...]]]}
"""

import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("BGE_M3_MODEL", "BAAI/bge-m3")
MAX_TEXTS = 64
MAX_TEXT_LENGTH = 2000
MAX_BODY_BYTES = 1_000_000
MAX_TOKENS = 512

# BAAI/bge-m3 ships PyTorch weights at the root; skip the ONNX export and sparse head.
path = Path(snapshot_download(MODEL, allow_patterns=[
    "config.json", "tokenizer*.json", "special_tokens_map.json", "sentencepiece.bpe.model",
    "pytorch_model.bin", "colbert_linear.pt",
]))
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModel.from_pretrained(path).eval()
colbert_linear = torch.nn.Linear(model.config.hidden_size, model.config.hidden_size)
colbert_linear.load_state_dict(torch.load(path / "colbert_linear.pt", map_location="cpu", weights_only=True))
colbert_linear.eval()
lock = threading.Lock()


@torch.inference_mode()
def embed(texts: list[str], dense: bool, colbert: bool) -> dict:
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    with lock:
        hidden = model(**batch).last_hidden_state
    result = {}
    if dense:
        # Same as FlagEmbedding's BGEM3: the normalized [CLS] state.
        result["dense_vecs"] = torch.nn.functional.normalize(hidden[:, 0], dim=-1).tolist()
    if colbert:
        # Project every token but <s>, keep real tokens without the trailing </s>, normalize each.
        # A shared </s> vector would otherwise match every document and dilute short entity tokens.
        vectors = colbert_linear(hidden[:, 1:])
        lengths = (batch["attention_mask"].sum(dim=1) - 2).clamp(min=1)
        result["colbert_vecs"] = [
            torch.nn.functional.normalize(vectors[i, : lengths[i]], dim=-1).tolist() for i in range(len(texts))
        ]
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = "BgeM3"

    def do_GET(self):
        if self.path == "/health":
            return self.json({"model": MODEL, "status": "ok"})
        self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.path != "/embed":
            return self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY_BYTES:
            return self.json({"error": "Request body missing or too large"}, HTTPStatus.BAD_REQUEST)
        try:
            body = json.loads(self.rfile.read(length))
            texts = body["texts"]
            dense = bool(body.get("return_dense", True))
            colbert = bool(body.get("return_colbert_vecs", False))
        except (ValueError, KeyError, TypeError):
            return self.json({"error": "Expected JSON with a 'texts' array"}, HTTPStatus.BAD_REQUEST)
        if (not isinstance(texts, list) or not 0 < len(texts) <= MAX_TEXTS
                or not all(isinstance(t, str) and 0 < len(t.strip()) and len(t) <= MAX_TEXT_LENGTH for t in texts)):
            return self.json({"error": f"'texts' must hold 1-{MAX_TEXTS} non-blank strings of at most {MAX_TEXT_LENGTH} characters"},
                             HTTPStatus.BAD_REQUEST)
        if not (dense or colbert):
            return self.json({"error": "Request at least one embedding type"}, HTTPStatus.BAD_REQUEST)
        self.json(embed(texts, dense, colbert))

    def json(self, payload, status=HTTPStatus.OK):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"BGE-M3 ({MODEL}) on http://{host}:{port}/embed", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
