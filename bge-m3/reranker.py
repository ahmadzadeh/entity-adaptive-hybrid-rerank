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
"""Local multilingual cross-encoder: POST /rerank {query, texts}."""

import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "BAAI/bge-reranker-v2-m3"
torch.set_num_threads(int(os.environ.get("RERANKER_THREADS", "4")))
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
lock = threading.Lock()


@torch.inference_mode()
def rerank(query: str, texts: list[str]) -> list[float]:
    scores = []
    with lock:
        for offset in range(0, len(texts), 8):
            pairs = [[query, text] for text in texts[offset:offset + 8]]
            batch = tokenizer(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt")
            scores.extend(model(**batch).logits.view(-1).float().sigmoid().tolist())
    return scores


class Handler(BaseHTTPRequestHandler):
    server_version = "BgeReranker"

    def do_GET(self):
        if self.path == "/health":
            return self.json({"model": MODEL, "status": "ok"})
        self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.path != "/rerank":
            return self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 1_000_000:
                raise ValueError("Request body missing or too large")
            body = json.loads(self.rfile.read(length))
            query, texts = body["query"], body["texts"]
            if not isinstance(query, str) or not 0 < len(query.strip()) <= 1000:
                raise ValueError("Expected a non-blank query of at most 1000 characters")
            if (not isinstance(texts, list) or not 0 < len(texts) <= 200
                    or not all(isinstance(text, str) and 0 < len(text.strip()) <= 2000 for text in texts)):
                raise ValueError("Expected 1-200 non-blank texts of at most 2000 characters")
        except (ValueError, KeyError, TypeError) as error:
            return self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        try:
            self.json({"model": MODEL, "scores": rerank(query, texts)})
        except Exception:
            self.json({"error": "Reranker inference failed"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def json(self, payload, status=HTTPStatus.OK):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    host = os.environ.get("RERANKER_HOST", "127.0.0.1")
    port = int(os.environ.get("RERANKER_PORT", "8001"))
    print(f"{MODEL} on http://{host}:{port}/rerank", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()