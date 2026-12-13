"""LLM client wrapper: disk cache, retries, timeout, cost logging, daily cap, three client kinds.

* LiveClient  - calls the Anthropic API (only when a key exists).
* FakeLLM     - deterministic TEST DOUBLE used by pytest. Never used for reported numbers.
* None client - 'cached' mode: only recorded responses in data/llm_cache/ can be served.

The wrapper has no tools, never streams, and always sends temperature 0 with bounded output.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import config
from core import db, observe


class LLMUnavailable(Exception):
    """Cached mode with no recorded response (or no key and no cache)."""


class LLMCapReached(Exception):
    """Guard 7: the daily LLM call cap is used up."""


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cache_hit: bool
    model: str
    prompt_version: str
    cost_usd: float


def estimate_cost(in_tok: int, out_tok: int) -> float:
    """Tokens x PLACEHOLDER prices from config (verify current pricing)."""
    return in_tok / 1e6 * config.PRICE_PER_MTOK_INPUT + out_tok / 1e6 * config.PRICE_PER_MTOK_OUTPUT


class LiveClient:
    """Thin wrapper over the official anthropic SDK. One method, no tools."""

    def __init__(self, api_key: str) -> None:
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key, timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0)

    def complete(self, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        a = self._anthropic
        kwargs = dict(model=config.LLM_MODEL, max_tokens=max_tokens, system=system,
                      messages=[{"role": "user", "content": user}])
        last: Exception | None = None
        for attempt in range(config.LLM_MAX_RETRIES + 1):
            try:
                try:
                    msg = self.client.messages.create(temperature=config.LLM_TEMPERATURE, **kwargs)
                except a.BadRequestError as exc:  # some newer models reject sampling parameters
                    if "temperature" not in str(exc).lower():
                        raise
                    msg = self.client.messages.create(**kwargs)
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                return text, msg.usage.input_tokens, msg.usage.output_tokens
            except (a.APIConnectionError, a.APITimeoutError, a.RateLimitError, a.InternalServerError) as exc:
                last = exc
                time.sleep(1.5 * (attempt + 1))
        raise LLMUnavailable(f"LLM request failed after retries: {last}")


class OllamaClient:
    """Free local LLM through Ollama's HTTP API (no key, no internet). Same interface as LiveClient."""

    def __init__(self, model: str | None = None, url: str | None = None) -> None:
        self.model, self.url = model or config.OLLAMA_MODEL, (url or config.OLLAMA_URL).rstrip("/")

    @staticmethod
    def installed_models(url: str | None = None, timeout: float = 0.7) -> list[str]:
        """Names of pulled models, or [] when Ollama is not running."""
        import urllib.request

        try:
            with urllib.request.urlopen((url or config.OLLAMA_URL).rstrip("/") + "/api/tags", timeout=timeout) as r:
                return [m["name"] for m in json.loads(r.read())["models"]]
        except Exception:
            return []

    @classmethod
    def detect(cls) -> "OllamaClient | None":
        """A client for the preferred model if Ollama is up and has at least one model pulled."""
        names = cls.installed_models()
        if not names:
            return None
        want = config.OLLAMA_MODEL
        pick = want if want in names else next((n for n in names if n.split(":")[0] == want.split(":")[0]), names[0])
        return cls(pick)

    def complete(self, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        import urllib.request

        body = {"model": self.model, "stream": False, "format": "json",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 4096}}
        req = urllib.request.Request(self.url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=config.OLLAMA_TIMEOUT_SECONDS) as r:
                d = json.loads(r.read())
        except Exception as exc:
            raise LLMUnavailable(f"Ollama request failed: {exc}") from exc
        return d["message"]["content"], int(d.get("prompt_eval_count", 0)), int(d.get("eval_count", 0))


class GeminiClient:
    """Google Gemini over plain HTTPS (free tier available). Same interface as LiveClient, no tools."""

    def __init__(self, api_key: str, model: str | None = None, url: str | None = None) -> None:
        self._key, self.model = api_key.strip(), model or config.GEMINI_MODEL
        self.url = (url or config.GEMINI_URL).rstrip("/")

    def complete(self, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        import urllib.error
        import urllib.request

        gen = {"temperature": config.LLM_TEMPERATURE, "maxOutputTokens": max(max_tokens, 4096),
               "responseMimeType": "application/json", "thinkingConfig": {"thinkingLevel": "MINIMAL"}}
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
        last = "no attempt"
        for attempt in range(config.LLM_MAX_RETRIES + 2):
            req = urllib.request.Request(f"{self.url}/{self.model}:generateContent", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "x-goog-api-key": self._key})
            try:
                with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT_SECONDS) as r:
                    d = json.loads(r.read())
                parts = d["candidates"][0]["content"]["parts"]
                u = d.get("usageMetadata", {})
                return ("".join(p.get("text", "") for p in parts if not p.get("thought")), int(u.get("promptTokenCount", 0)),
                        int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0)))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:200]
                last = f"HTTP {exc.code}: {detail}"
                if exc.code == 400 and "thinking" in detail.lower() and "thinkingConfig" in gen:
                    gen.pop("thinkingConfig")  # some models reject it
                    continue
                if exc.code not in (429, 500, 502, 503, 504):
                    break
                time.sleep(2 * (attempt + 1))
            except (KeyError, IndexError):
                return "", 0, 0  # blocked or empty reply: schema check fails closed
            except Exception as exc:
                last = str(exc)
                time.sleep(2)
        raise LLMUnavailable(f"Gemini request failed ({last})")


class FakeLLM:
    """TEST DOUBLE. Looks up the ground-truth extraction for a text (or parses nothing) - no network.

    mode='honest'  : reports suspicious_instructions_found when the truth says the text has an injection.
    mode='silent'  : simulates a model that was FOOLED/silent: never reports suspicious instructions.
    fail_first=N   : first N extraction calls return invalid JSON (tests retry + EXTRACTION_FAILED).
    """

    def __init__(self, truth: dict[str, dict] | None = None, mode: str = "honest", fail_first: int = 0,
                 confidence: float = 0.97) -> None:
        self.truth = {self._key(k): v for k, v in (truth or {}).items()}
        self.mode, self.fail_first, self.confidence = mode, fail_first, confidence
        self.calls: list[tuple[str, str]] = []

    @staticmethod
    def _key(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def complete(self, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        self.calls.append((system[:40], user))
        if "<invoice_text>" in user:
            if self.fail_first > 0:
                self.fail_first -= 1
                return "Sorry, here is the invoice: {not json", 300, 12
            text = re.search(r"<invoice_text>\n?(.*?)\n?</invoice_text>", user, re.S).group(1)
            rec = self.truth.get(self._key(text))
            if rec is None:
                raise LLMUnavailable("FakeLLM has no ground truth for this text")
            out = dict(rec["extraction"])
            out["extraction_confidence"] = rec.get("confidence", self.confidence)
            out["suspicious_instructions_found"] = bool(rec.get("has_injection")) and self.mode == "honest"
            out["notes"] = "instruction-like text ignored" if out["suspicious_instructions_found"] else ""
            return json.dumps(out), max(1, len(user) // 4), max(1, len(json.dumps(out)) // 4)
        data = json.loads(user)
        codes = ", ".join(r["code"] for r in data.get("reasons", []))
        out = {"summary": f"Invoice {data.get('invoice_number')} was routed to {data.get('route')} because of: {codes}. "
                          "Check the listed reasons first.",
               "vendor_email": f"Hello,\n\nWe are reviewing invoice {data.get('invoice_number')} ({codes}). "
                               f"Could you confirm the details?\n\nAccounts Payable, {data.get('company')}"}
        return json.dumps(out), max(1, len(user) // 4), 90


from core.offline import OfflineExtractor  # noqa: E402

OFFLINE_TYPES = (OfflineExtractor,)


class LLMService:
    """All LLM traffic goes through here: cap -> cache -> client -> log. Guard 7 lives in `call`."""

    def __init__(self, conn: sqlite3.Connection, client=None, cache_dir: Path | None = None) -> None:
        self.conn, self.client = conn, client
        self.cache_dir = Path(cache_dir) if cache_dir else config.CACHE_DIR
        self.use_disk_cache = not isinstance(client, FakeLLM)
        self.write_cache = not isinstance(client, OFFLINE_TYPES)
        self.model_name = getattr(client, "model", None) or config.LLM_MODEL
        if isinstance(client, OllamaClient) and cache_dir is None:
            self.cache_dir = config.LOCAL_CACHE_DIR
        self.enforce_cap = True   # batch/eval replays of recorded responses turn these two off
        self.record = True

    @property
    def mode(self) -> str:
        if isinstance(self.client, FakeLLM):
            return "fake"
        if isinstance(self.client, GeminiClient):
            return "gemini"
        if isinstance(self.client, OllamaClient):
            return "local"
        return "offline" if isinstance(self.client, OFFLINE_TYPES) else ("live" if self.client else "cached")

    @classmethod
    def from_config(cls, conn: sqlite3.Connection) -> "LLMService":
        key = config.get_api_key()
        from core.offline import OfflineExtractor

        if key:
            return cls(conn, LiveClient(key))
        gemini = config.get_api_key("GEMINI_API_KEY")
        if gemini:
            return cls(conn, GeminiClient(gemini))
        local = OllamaClient.detect()  # no key: free local LLM if Ollama is running, else the offline parser
        return cls(conn, local) if local else cls(conn, OfflineExtractor())

    # -- cache ---------------------------------------------------------------
    def cache_key(self, prompt_version: str, system: str, user: str) -> str:
        return hashlib.sha256("\x00".join([prompt_version, self.model_name, system, user]).encode()).hexdigest()

    def _read(self, key: str) -> dict | None:
        p = self.cache_dir / f"{key}.json"
        return json.loads(p.read_text(encoding="utf-8")) if self.use_disk_cache and p.exists() else None

    def _write(self, key: str, rec: dict) -> None:
        if self.use_disk_cache and self.write_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")

    def has_cached(self, prompt_version: str, system: str, user: str) -> bool:
        return self._read(self.cache_key(prompt_version, system, user)) is not None

    # -- the one entry point ---------------------------------------------------
    def call(self, purpose: str, prompt_version: str, system: str, user: str, max_tokens: int,
             invoice_id: str | None = None) -> LLMResult:
        cap = int(db.get_setting(self.conn, "llm_daily_call_cap"))
        if self.enforce_cap and observe.llm_calls_today(self.conn) >= cap:
            observe.log_event(self.conn, invoice_id, "GUARD_FIRED", outcome="LLM_CAP_REACHED",
                              detail={"guard": "llm_daily_call_cap", "cap": cap})
            raise LLMCapReached(f"Daily LLM call cap ({cap}) reached")
        key = self.cache_key(prompt_version, system, user)
        rec = self._read(key)
        hit = rec is not None
        t0 = time.perf_counter()
        if rec is None:
            if self.client is None:
                raise LLMUnavailable("Live LLM unavailable and no recorded response for this input.")
            text, in_tok, out_tok = self.client.complete(system, user, max_tokens)
            rec = {"prompt_version": prompt_version, "model": self.model_name, "input_tokens": in_tok,
                   "output_tokens": out_tok, "text": text, "recorded_at": db.now_iso()}
            self._write(key, rec)
        latency = (time.perf_counter() - t0) * 1000
        cost = 0.0 if (hit or isinstance(self.client, (OllamaClient, GeminiClient))) else estimate_cost(rec["input_tokens"], rec["output_tokens"])
        if self.record:
            observe.log_llm_call(self.conn, invoice_id, purpose, prompt_version, rec["model"], rec["input_tokens"],
                                 rec["output_tokens"], latency, cost, hit, "ok")
        return LLMResult(rec["text"], rec["input_tokens"], rec["output_tokens"], latency, hit, rec["model"],
                         prompt_version, cost)
