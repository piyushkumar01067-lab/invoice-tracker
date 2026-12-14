# The six layers: layer -> files -> what it does

The model sits in the middle; code runs on both sides of it. Only layer 4 changes anything.

| # | Layer | Files | What it does |
|---|---|---|---|
| 1 | **Trigger** | `app.py` (Submit page), `core/trigger.py`, `core/pipeline.py` (`process_text`, `process_structured`) | An invoice arrives as pasted text, an uploaded `.txt`/`.pdf`, the structured form, a sample, or a batch row. Before any LLM call, code enforces the size limit, the allowed file types, strips control characters and runs the regex scan for injection patterns. |
| 2 | **Data** | `core/db.py`, `core/data_access.py`, `data/*.csv` | Loads vendor master, PO, PO lines, goods receipts and invoice history from SQLite (seeded from the CSVs). `build_context` gathers everything a decision needs, "as of" the invoice's own position in time, so history never leaks the future. |
| 3 | **Decide** | `core/extract.py` + `prompts/extract_v1.txt` (LLM call A), `core/rules.py`, `core/features.py`, `core/model.py`, `core/decide.py`, `core/explain.py` + `prompts/explain_v1.txt` (LLM call B) | (a) The LLM turns messy text into JSON; code validates it against a schema, recomputes the arithmetic and cross-checks vendor/PO/bank against the database. (b) 20 deterministic rules. (c) A small scikit-learn risk model that can only escalate an AUTO_APPROVE. (d) `decide.py` takes the strictest route and seals the decision. The LLM never chooses the route, never sees limits, has no tools. Call B writes reviewer text from structured reason codes only and cannot change a route. |
| 4 | **Act** | `core/act.py` | The only code that writes payments, queues invoices or changes invoice status. Accepts only a sealed `Decision` from `decide.py`; reads the amount from the database, not from the decision; reviewer approve/reject also lives here. |
| 5 | **Guard** | `core/guards.py` (+ enforcement points in `core/act.py`, `core/llm.py`, `core/trigger.py`, `core/decide.py`) | Hard limits in code: kill switch, per-invoice and daily auto-pay caps, never auto-pay a new vendor or a recent bank change, idempotency (also a DB unique constraint), route can only get stricter, LLM daily call cap, LLM input bounds, LLM output can never trigger payment, every fired guard audit-logged. |
| 6 | **Observe** | `core/observe.py`, `core/llm.py` (call log), app pages "Audit log & metrics" and "Settings" | Append-only audit log (SQL triggers forbid UPDATE/DELETE) including every LLM call (prompt version, model, tokens, latency, cost estimate, cache or live), metrics, weekly audit sample, stop threshold that flips the kill switch OFF, alerts as banners. |

## Which layers the old manual process lacked

Assumed manual process: an AP clerk reads each invoice, keys it in, eyeballs it against the PO, and a manager approves large ones.

| Layer | Manual process | Gap |
|---|---|---|
| Trigger | Invoices arrive by email/PDF and sit in an inbox | No intake validation or screening of what the document says |
| Data | Clerk looks things up by hand in several systems | Slow, inconsistent; history (duplicates, split patterns, bank changes) is rarely checked |
| Decide | Judgement by one person | No consistent rules, no risk score, tolerance applied by feel |
| Act | Clerk or manager releases payment | Fine, but nothing stops a mis-click or a forged approval |
| **Guard** | Largely absent: approval limits exist on paper, no caps, no kill switch, no idempotency | **Missing layer** |
| **Observe** | Little or none: no complete audit trail, no sampling, no stop rule | **Missing layer** |

So the manual process effectively lacked layers **5 (Guard)** and **6 (Observe)**, and had weak versions of 1 (Trigger) and 2 (Data).
