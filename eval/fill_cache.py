"""Record real LLM responses into data/llm_cache/ so the app (cached mode) and the evals work without a key.

Run once with a key:   $env:ANTHROPIC_API_KEY="sk-ant-..." ; python -m eval.fill_cache
It records: (1) extraction for every demo sample and the ~200-text evaluation sample, (2) the reviewer
explanations for the demo samples (run in app order on a fresh database). Cost is printed at the end.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import config
from core import data_access as da, db, extract, model as M, pipeline, samples, trigger
from core.llm import LiveClient, LLMService
from eval.sampling import eval_sample_ids


def main() -> None:
    key = config.get_api_key()
    if not key:
        raise SystemExit("Set ANTHROPIC_API_KEY first (this script calls the real API and writes data/llm_cache/).")
    conn = db.ensure_seeded(Path(tempfile.mkdtemp()) / "fill.sqlite")
    svc = LLMService(conn, LiveClient(key))
    svc.enforce_cap = False
    demo = [s["invoice_id"] for s in samples.list_samples()]
    ids = list(dict.fromkeys(demo + eval_sample_ids(200)))
    print(f"recording extraction for {len(ids)} texts (cache hits are free)...")
    for n, i in enumerate(ids, 1):
        extract.extract_invoice(svc, trigger.sanitize_text(da.seed_text(i)["text"]), i)
        if n % 25 == 0:
            print(f"  {n}/{len(ids)}")
    print("recording reviewer explanations for the demo samples (fresh DB, app order)...")
    model = M.load_model(conn)
    for i in demo:
        pipeline.process_text(conn, svc, samples.sample_text(i), model)
    row = conn.execute("SELECT COUNT(*), COALESCE(SUM(cost_usd),0), COALESCE(SUM(cache_hit),0) FROM llm_calls").fetchone()
    print(f"done: {row[0]} calls, {row[2]} cache hits, estimated spend ${row[1]:.4f} (placeholder prices: verify pricing).")
    print("next: python -m eval.llm_eval ; python -m eval.run_eval ; python -m eval.cost ; python -m eval.make_report_inputs")


if __name__ == "__main__":
    main()
