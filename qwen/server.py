# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.5", "transformers>=4.51", "huggingface_hub>=0.24"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Local Qwen3-Embedding server: dense vectors over HTTP, without a container.

POST /embed {"texts": [...]} -> {"dense_vecs": [[...]]}

Texts are embedded as given. Queries must already carry the instruction
(see src/embeddings/qwen-query-format.ts); documents are sent without one,
as the official model card recommends.

Pooling is last-token with left padding, then L2 normalization, following
https://huggingface.co/Qwen/Qwen3-Embedding-0.6B.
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

MODEL = os.environ.get("QWEN_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
MAX_TEXTS = 64
MAX_TEXT_LENGTH = 2000
MAX_BODY_BYTES = 1_000_000
MAX_TOKENS = 512

path = Path(snapshot_download(MODEL))
tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
model = AutoModel.from_pretrained(path, torch_dtype=torch.float32).eval()
lock = threading.Lock()


@torch.inference_mode()
def embed(texts: list[str]) -> list[list[float]]:
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    with lock:
        hidden = model(**batch).last_hidden_state
    # Left padding puts every sequence's final real token at the last position.
    pooled = hidden[:, -1]
    return torch.nn.functional.normalize(pooled, dim=-1).tolist()


class Handler(BaseHTTPRequestHandler):
    server_version = "QwenEmbedding"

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
            texts = json.loads(self.rfile.read(length))["texts"]
        except (ValueError, KeyError, TypeError):
            return self.json({"error": "Expected JSON with a 'texts' array"}, HTTPStatus.BAD_REQUEST)
        if (not isinstance(texts, list) or not 0 < len(texts) <= MAX_TEXTS
                or not all(isinstance(t, str) and 0 < len(t.strip()) and len(t) <= MAX_TEXT_LENGTH for t in texts)):
            return self.json({"error": f"'texts' must hold 1-{MAX_TEXTS} non-blank strings of at most {MAX_TEXT_LENGTH} characters"},
                             HTTPStatus.BAD_REQUEST)
        self.json({"dense_vecs": embed(texts)})

    def json(self, payload, status=HTTPStatus.OK):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8002"))
    print(f"Qwen embedding ({MODEL}) on http://{host}:{port}/embed", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
