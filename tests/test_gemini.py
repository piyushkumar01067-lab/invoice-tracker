"""GeminiClient against a tiny fake server: request shape, key only in a header, fail-closed on errors."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from core import llm, pipeline, samples
from core.llm import GeminiClient


def serve(handler):
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/models"


def test_gemini_end_to_end(conn, truth, tmp_path, risk_model):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["x-goog-api-key"], body))
            text, a, b = llm.FakeLLM(truth).complete("", body["contents"][0]["parts"][0]["text"], 100)
            data = json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}],
                               "usageMetadata": {"promptTokenCount": a, "candidatesTokenCount": b}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv, url = serve(H)
    try:
        svc = llm.LLMService(conn, GeminiClient("SECRETKEY", "gemini-3.5-flash-lite", url), cache_dir=tmp_path)
        assert svc.mode == "gemini"
        r = pipeline.process_text(conn, svc, samples.sample_text("DEMO-01"), risk_model)
    finally:
        srv.shutdown()
    path, key, body = seen[0]
    assert r.outcome == "PAID" and path.endswith("gemini-3.5-flash-lite:generateContent") and key == "SECRETKEY"
    assert "SECRETKEY" not in path and "tools" not in body and body["generationConfig"]["temperature"] == 0
    logs = " ".join(str(tuple(x)) for x in conn.execute("SELECT * FROM audit_log"))
    assert "SECRETKEY" not in logs


def test_gemini_bad_key_is_unavailable_not_a_crash(conn, tmp_path):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()

    srv, url = serve(H)
    try:
        r = pipeline.process_text(conn, llm.LLMService(conn, GeminiClient("bad", "m", url), cache_dir=tmp_path), "Invoice text PO-10001")
    finally:
        srv.shutdown()
    assert r.status == "llm_unavailable" and "403" in r.message
