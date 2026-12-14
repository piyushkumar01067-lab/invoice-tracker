# Three-way invoice matcher (with an LLM in the middle)

A working demo of an accounts-payable **three-way match** for a fictional manufacturer (Northfield Packaging Co.). A vendor invoice arrives as messy text; an LLM extracts the fields; plain code validates them, compares them with the purchase order and goods receipt, applies approval and fraud controls, and routes the invoice to `AUTO_APPROVE`, `HOLD`, `HUMAN_REVIEW` or `REJECT`. **The model sits in the middle and code runs on both sides**: the LLM only extracts fields and writes reviewer text; it never picks a route, never sees limits, has no tools, and a route can only get stricter after the rules. No real money moves ("pay" writes a row to a `payments` table). Built for the RPA course assignment "The Teardown"; see `docs/SIX_LAYERS.md`.

```
Trigger -> Data -> Decide (LLM extract -> rules -> ML risk -> route) -> Guard -> Act -> Observe
```

## Run locally

Python 3.11.

```powershell
pip install -r requirements.txt
streamlit run app.py
```

* **Without an API key (free)** the app runs in **OFFLINE** mode (badge in the sidebar): a rule-based text parser (`core/offline.py`, not an LLM) stands in for the extraction call. Samples and pasted text in the formats the generator produces work end to end; text in other layouts goes to HUMAN_REVIEW. Recorded responses in `data/llm_cache/` are used first when present. This repository ships with an empty cache (built without a key). The parser cannot notice instructions in text, so in this mode the regex scan, bank-token check and rules are the injection defences.
* **Free real LLM (no key): Ollama.** Install Ollama (ollama.com), run `ollama pull llama3.1:8b`, leave it running, then start the app: the badge reads **LOCAL** and extraction uses that model on your machine (temperature 0, no tools, same validation, rules and guards). Priority: API key, then Ollama, then the offline parser. Override the model with `$env:OLLAMA_MODEL="qwen2.5:3b"`. Local answers are cached in `data/llm_cache_local/`. Evaluate it for free with `python -m eval.llm_eval --local --n 50` (about 10 s per text on a laptop CPU).
* **Gemini (free tier):** set `GEMINI_API_KEY` in Streamlit Secrets (or the environment), or paste your own key in the sidebar box. Model `gemini-3.5-flash-lite` (change with `GEMINI_MODEL`). Order of choice: sidebar key, Anthropic key, Gemini key, Ollama, offline parser. Google may use free-tier content to improve its products, so send demo data only.
* **With a key** the app runs **LIVE** and records every response into `data/llm_cache/` (keyed by prompt version + model + input) so reruns are free and reproducible.

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."     # or copy .streamlit/secrets.toml.example to .streamlit/secrets.toml
streamlit run app.py
```

Never commit a key (`.gitignore` excludes `.streamlit/secrets.toml`).

### Everything else

```powershell
python -m data.generate_data          # regenerate CSVs + invoice texts (deterministic, seed 42)
pytest -q                             # 57 tests + 1 live test (skipped), no key, no network (FakeLLM)
python -m eval.run_eval               # holdout routing evaluation + stop threshold
python -m eval.llm_eval               # extraction accuracy + injection resistance (needs recordings)
python -m eval.cost                   # cost per decision with every assumption in a table
python -m eval.make_report_inputs     # writes docs/REPORT_INPUTS.md
```

### Fill the cache (once, with a key)

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
python -m eval.fill_cache             # ~230 extraction calls + demo explanations, cents at Haiku-class prices
python -m eval.llm_eval ; python -m eval.run_eval ; python -m eval.cost ; python -m eval.make_report_inputs
git add data/llm_cache ; git commit -m "Record LLM responses"
```

Until then these numbers are **not real**: extraction accuracy, schema-failure rate, LLM injection resistance, full-system routing with extraction, and measured token counts (cost uses a labelled estimate). Everything else is computed.

## Deploy on Streamlit Community Cloud

1. Push this folder to a **GitHub** repository (public or private). Commit `data/*.csv`, `data/invoice_texts/` and `data/llm_cache/`; do **not** commit secrets or `*.sqlite` (git-ignored).
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app** -> *Deploy a public app from GitHub*.
3. Pick the repository and branch, set **Main file path** to `app.py`.
4. Open **Advanced settings**: choose **Python 3.11**, and paste into **Secrets**:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
5. Click **Deploy**. The first start seeds the SQLite database from the CSVs (a few seconds). The sidebar badge should read **LLM mode: LIVE**.
6. Share the app URL.

**Why set a low spend limit on the key.** The app has no login (so a grader can open the link and use it), which means anyone with the URL can trigger LLM calls on your key. Create a dedicated key in the Anthropic console with a small monthly spend limit (for example $5), and keep the in-app `LLM daily call cap` (Settings, default 200) as a second brake. The cap counts every request, cache hits included.

**State resets on redeploy.** Streamlit Cloud storage is ephemeral: the SQLite file (payments, queue, audit log) is rebuilt from the CSVs whenever the app restarts or is redeployed. Settings has a *Reset demo database* button.

## Try the app

1. **Submit an invoice** -> pick a sample (all error types + 6 prompt-injection cases), **Load sample**, **Process invoice**. You see the raw text next to the extracted fields, every rule result, the risk score and its top drivers, any guard that fired, the route, and for flagged items a reviewer summary and a draft vendor email (copy icon; never sent). You can also paste your own text, upload `.txt`/`.pdf`, or use the structured form.
2. **Review queue** -> approve or reject with a mandatory typed reason (approval goes through the guards and is audit-logged).
3. **Audit log & metrics** -> append-only audit log, LLM call log (prompt version, model, tokens, latency, cost, cache/live), payments, weekly audit sample with the stop threshold.
4. **Batch run (holdout)** -> replay held-out invoices, see the confusion matrix and false-approve / false-hold rates.
5. **Settings** -> kill switch, limits, LLM mode and today's call count, who owns each setting, reset button.

Five click-by-click acceptance cases are in `docs/TEST_CASES.md` (and automated in `tests/`).

**Paste-ready display cases:** `testcases/` holds 20 invoices per route (80 files) with expected results in `testcases/INDEX.md` (regenerate with `python -m eval.make_testcases`). After updating from an older copy, delete `invoice_matcher.sqlite` or use *Reset demo database* so their purchase orders are loaded.

## Layout

```
app.py                 Streamlit app (5 pages)         config.py   every threshold and LLM setting
core/trigger.py        intake bounds, injection scan   core/data_access.py, db.py   data layer
core/llm.py            cache, retries, cap, cost log   core/extract.py, explain.py   the two LLM calls
core/rules.py          20 deterministic rules          core/features.py, model.py    risk model
core/decide.py         route + sealed Decision         core/guards.py, act.py        guards + the only writer
core/observe.py        audit log, metrics, stop rule   core/pipeline.py              orchestration
prompts/               extract_v1.txt, explain_v1.txt  data/generate_data.py         synthetic data + texts
eval/                  run_eval, llm_eval, cost, fill_cache, make_report_inputs
tests/                 unit, guard, e2e (FakeLLM), AppTest; docs/ six layers, test cases, report inputs
```

## Honest limitations

* **Labels come from the data generator's construction, not human auditors.** Accuracy here is an upper bound. The ML model "beats" the rules only on a planted `anomalous_amount` pattern the generator makes separable.
* Regex injection patterns and the injection wordings were written by the same author; unseen phrasing may evade the regex.
* `claude-haiku-5-5` and the per-token prices in `config.py` are settings to **verify** against the current Anthropic docs before relying on cost numbers.
