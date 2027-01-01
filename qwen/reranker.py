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
"""Local Qwen3-Reranker server: POST /rerank {query, texts, instruction?} -> {model, scores}.

Each score is the model's probability that the answer to "does the Document meet the
requirements of the Query and the Instruct" is "yes", following
https://huggingface.co/Qwen/Qwen3-Reranker-0.6B. Scores are in [0, 1] and, unlike a
sigmoid cross-encoder, can be used with an absolute threshold.
"""

import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("QWEN_RERANKER_MODEL", "Qwen/Qwen3-Reranker-0.6B")
DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
MAX_TEXTS = 200
MAX_TEXT_LENGTH = 2000
MAX_BODY_BYTES = 1_000_000
MAX_TOKENS = 1024
BATCH_SIZE = 16

torch.set_num_threads(int(os.environ.get("QWEN_RERANKER_THREADS", min(16, os.cpu_count() or 4))))
tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
token_no = tokenizer.convert_tokens_to_ids("no")
token_yes = tokenizer.convert_tokens_to_ids("yes")
prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
          "provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
lock = threading.Lock()


@torch.inference_mode()
def rerank(query: str, texts: list[str], instruction: str) -> list[float]:
    pairs = [f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {text}" for text in texts]
    scores = []
    with lock:
        for offset in range(0, len(pairs), BATCH_SIZE):
            batch = tokenizer(pairs[offset:offset + BATCH_SIZE], padding=False, truncation="longest_first",
                              return_attention_mask=False, max_length=MAX_TOKENS - len(prefix_tokens) - len(suffix_tokens))
            batch["input_ids"] = [prefix_tokens + ids + suffix_tokens for ids in batch["input_ids"]]
            batch = tokenizer.pad(batch, padding=True, return_tensors="pt")
            logits = model(**batch).logits[:, -1, :]
            yes_no = torch.stack([logits[:, token_no], logits[:, token_yes]], dim=1)
            scores.extend(torch.nn.functional.log_softmax(yes_no, dim=1)[:, 1].exp().tolist())
    return scores


class Handler(BaseHTTPRequestHandler):
    server_version = "QwenReranker"

    def do_GET(self):
        if self.path == "/health":
            return self.json({"model": MODEL, "status": "ok"})
        self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.path != "/rerank":
            return self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("Request body missing or too large")
            body = json.loads(self.rfile.read(length))
            query, texts = body["query"], body["texts"]
            instruction = body.get("instruction") or DEFAULT_INSTRUCTION
            if not isinstance(query, str) or not 0 < len(query.strip()) <= 1000:
                raise ValueError("Expected a non-blank query of at most 1000 characters")
            if not isinstance(instruction, str) or len(instruction) > 1000:
                raise ValueError("Expected an instruction of at most 1000 characters")
            if (not isinstance(texts, list) or not 0 < len(texts) <= MAX_TEXTS
                    or not all(isinstance(t, str) and 0 < len(t.strip()) <= MAX_TEXT_LENGTH for t in texts)):
                raise ValueError(f"Expected 1-{MAX_TEXTS} non-blank texts of at most {MAX_TEXT_LENGTH} characters")
        except (ValueError, KeyError, TypeError) as error:
            return self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        try:
            self.json({"model": MODEL, "scores": rerank(query, texts, instruction)})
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
    host = os.environ.get("QWEN_RERANKER_HOST", "127.0.0.1")
    port = int(os.environ.get("QWEN_RERANKER_PORT", "8003"))
    print(f"Qwen reranker ({MODEL}) on http://{host}:{port}/rerank", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
