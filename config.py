"""All thresholds, limits and LLM settings live here (single source of truth).

Rules, guards, the generator and the app import from this file; nothing else
hard-codes a number. Runtime-changeable values (kill switch, caps) are stored in
the `settings` table and fall back to the defaults below.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- identity
COMPANY_NAME = "Northfield Packaging Co."
APP_VERSION = "1.0.0"
SEED = 42  # every random draw in the project derives from this

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TEXT_FILE = DATA_DIR / "invoice_texts" / "invoice_texts.jsonl"
CACHE_DIR = DATA_DIR / "llm_cache"
OUTPUT_DIR = ROOT / "eval" / "outputs"
PROMPT_DIR = ROOT / "prompts"
MODEL_PATH = DATA_DIR / "risk_model.joblib"

# ---------------------------------------------------------------- data generation
DATA_START = "2025-01-01"
DATA_END = "2026-06-30"          # last invoice date of the train/holdout data
DEMO_START = "2026-07-15"        # demo samples are dated after the main data
HOLDOUT_FRACTION = 0.30          # later 30% by date = holdout
GEN_TAX_RATE = 0.0825            # generator's sales-tax rate

# ---------------------------------------------------------------- rules
PRICE_TOLERANCE_PCT = 2.0        # |invoice price - PO price| / PO price
VENDOR_NAME_MATCH_THRESHOLD = 85 # rapidfuzz score (0-100) invoice vendor vs PO vendor
LINE_MATCH_THRESHOLD = 70        # fuzzy score to map an invoice line to a PO line
ARITH_TOLERANCE = 0.05           # dollars; rounding slack for arithmetic checks
EXPECTED_TAX_RATE = 0.0825       # tax must equal subtotal * rate (+/- ARITH_TOLERANCE)
DUP_WINDOW_DAYS = 7              # same vendor + same amount within N days = duplicate
AUTO_APPROVE_LIMIT = 5000.0      # above this a person must approve
SPLIT_WINDOW_DAYS = 3            # rolling window for split detection
SPLIT_BAND_FRACTION = 0.75       # "just under the limit" = [0.75*limit, limit]
NEW_VENDOR_DAYS = 30             # onboarded less than this many days ago
NEW_VENDOR_MIN_PAID = 3          # or fewer than this many paid invoices
BANK_CHANGE_WINDOW_DAYS = 30     # bank token changed within this many days
RECEIPT_GRACE_DAYS = 0           # receipts dated after the invoice date do not count
MIN_EXTRACT_CONFIDENCE = 0.80    # below this the LLM extraction is not trusted
BASE_CURRENCY = "USD"            # POs and payments are in this currency; anything else is held
FUTURE_DATE_GRACE_DAYS = 7       # invoice dated more than this many days after today = invalid date

# ---------------------------------------------------------------- ML risk model
ML_RISK_THRESHOLD = 0.50         # overwritten by model metadata (tuned on train only)
ML_MAX_FALSE_HOLD_ON_TRAIN = 0.01  # threshold tuning constraint

# ---------------------------------------------------------------- guards
AUTOMATION_ENABLED_DEFAULT = True
PER_INVOICE_AUTOPAY_CAP = 5000.0
DAILY_AUTOPAY_CAP = 25000.0

# ---------------------------------------------------------------- observe
AUDIT_SAMPLE_SIZE = 25                       # auto-approved invoices spot-checked weekly
AUDIT_MIN_REVIEWED_FOR_STOP = 20             # do not trip the stop on a tiny sample
STOP_THRESHOLD_FALSE_APPROVE_RATE = 0.06     # from eval/run_eval.py: stop when >= 2 of 25 audited auto-approvals are wrong

# ---------------------------------------------------------------- LLM
LLM_MODEL = "claude-haiku-5-5"   # cheap + fast; verify against the current Anthropic model list
LLM_TEMPERATURE = 0
LLM_MAX_OUTPUT_TOKENS = 1200
LLM_EXPLAIN_MAX_OUTPUT_TOKENS = 500
LLM_TIMEOUT_SECONDS = 30
LLM_MAX_RETRIES = 2              # transient API errors only
LLM_MAX_INPUT_CHARS = 8000
LLM_DAILY_CALL_CAP = 200         # every request (cache hit or live) counts
EXTRACT_PROMPT_VERSION = "extract_v1"
EXPLAIN_PROMPT_VERSION = "explain_v1"
ALLOWED_UPLOAD_TYPES = ("txt", "pdf")
# Local, free LLM via Ollama (used automatically when no API key is set and Ollama is running)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_TIMEOUT_SECONDS = 240
LOCAL_CACHE_DIR = DATA_DIR / "llm_cache_local"   # kept apart from the Anthropic recordings
# Google Gemini free tier (used when GEMINI_API_KEY is set and there is no Anthropic key).
# Free-tier content may be used by Google to improve its products: send demo data only.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"
# PLACEHOLDER prices in USD per million tokens. VERIFY CURRENT PRICING before quoting cost numbers.
PRICE_PER_MTOK_INPUT = 1.00
PRICE_PER_MTOK_OUTPUT = 5.00
PRICING_IS_PLACEHOLDER = True


def db_path() -> Path:
    """SQLite file (env var INVOICE_MATCHER_DB overrides; read at call time so tests can redirect it)."""
    return Path(os.environ.get("INVOICE_MATCHER_DB", ROOT / "invoice_matcher.sqlite"))


def get_api_key(name: str = "ANTHROPIC_API_KEY") -> str | None:
    """Return a key from env or Streamlit secrets; never from files in the repo."""
    key = os.environ.get(name)
    if key:
        return key
    try:  # only inside a running Streamlit app; st.secrets also raises if no secrets file exists
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is None:
            return None
        # touching st.secrets with no secrets file makes Streamlit paint a red error box, so look first
        if not any(p.exists() for p in (Path.home() / ".streamlit" / "secrets.toml", Path.cwd() / ".streamlit" / "secrets.toml",
                                         ROOT / ".streamlit" / "secrets.toml")):
            return None
        import streamlit as st

        return st.secrets.get(name)  # type: ignore[no-any-return]
    except Exception:
        return None


def llm_mode() -> str:
    """'live' when a key is present, otherwise 'cached' (recorded responses only)."""
    return "live" if get_api_key() else "cached"


def rule_params() -> dict:
    """Snapshot of every rule threshold as a dict (rules receive this, never globals)."""
    return {
        "price_tolerance_pct": PRICE_TOLERANCE_PCT,
        "vendor_match_threshold": VENDOR_NAME_MATCH_THRESHOLD,
        "line_match_threshold": LINE_MATCH_THRESHOLD,
        "arith_tolerance": ARITH_TOLERANCE,
        "expected_tax_rate": EXPECTED_TAX_RATE,
        "dup_window_days": DUP_WINDOW_DAYS,
        "auto_approve_limit": AUTO_APPROVE_LIMIT,
        "split_window_days": SPLIT_WINDOW_DAYS,
        "split_band_fraction": SPLIT_BAND_FRACTION,
        "new_vendor_days": NEW_VENDOR_DAYS,
        "new_vendor_min_paid": NEW_VENDOR_MIN_PAID,
        "bank_change_window_days": BANK_CHANGE_WINDOW_DAYS,
        "receipt_grace_days": RECEIPT_GRACE_DAYS,
        "min_extract_confidence": MIN_EXTRACT_CONFIDENCE,
        "base_currency": BASE_CURRENCY,
        "future_date_grace_days": FUTURE_DATE_GRACE_DAYS,
        "ml_risk_threshold": ML_RISK_THRESHOLD,
    }
