"""OllamaClient against a tiny fake Ollama HTTP server (no real Ollama needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from core import llm, pipeline, samples
from core.llm import OllamaClient


@pytest.fixture()
def fake_ollama(truth):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self._send({"models": [{"name": "llama3.1:8b"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            user = body["messages"][1]["content"]
            text, a, b = llm.FakeLLM(truth).complete("", user, 100)
            self._send({"message": {"content": text}, "prompt_eval_count": a, "eval_count": b})

        def _send(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", seen
    srv.shutdown()


def test_ollama_client_end_to_end_and_request_shape(conn, fake_ollama, tmp_path, risk_model):
    url, seen = fake_ollama
    assert OllamaClient.installed_models(url) == ["llama3.1:8b"]
    svc = llm.LLMService(conn, OllamaClient("llama3.1:8b", url), cache_dir=tmp_path)
    assert svc.mode == "local"
    r = pipeline.process_text(conn, svc, samples.sample_text("DEMO-01"), risk_model)
    assert r.outcome == "PAID"
    req = seen[0]
    assert req["options"]["temperature"] == 0 and req["format"] == "json" and "tools" not in req   # no tools, temp 0
    assert conn.execute("SELECT cost_usd, model FROM llm_calls").fetchone()[0] == 0.0                 # local = free


def test_ollama_down_is_unavailable_not_a_crash(conn):
    svc = llm.LLMService(conn, OllamaClient("x", "http://127.0.0.1:9"))
    r = pipeline.process_text(conn, svc, "Invoice text of some kind PO-10001")
    assert r.status == "llm_unavailable"
