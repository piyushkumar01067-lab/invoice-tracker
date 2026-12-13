"""Shared fixtures: a seeded template DB (built once), a fresh copy per test, FakeLLM, risk model."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from core import db, llm, model as model_mod, samples  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--run-live", action="store_true", default=False, help="run tests that call the real API")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-live") and os.environ.get("ANTHROPIC_API_KEY"):
        return
    skip = pytest.mark.skip(reason="live API test: needs --run-live and ANTHROPIC_API_KEY")
    for it in items:
        if "live" in it.keywords:
            it.add_marker(skip)


@pytest.fixture(scope="session")
def template_db(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("tpl") / "template.sqlite"
    db.ensure_seeded(p).close()
    return p


@pytest.fixture()
def db_path(template_db, tmp_path, monkeypatch) -> Path:
    p = tmp_path / "t.sqlite"
    shutil.copy(template_db, p)
    monkeypatch.setenv("INVOICE_MATCHER_DB", str(p))
    return p


@pytest.fixture()
def conn(db_path):
    c = db.connect(db_path)
    yield c
    c.close()


@pytest.fixture(scope="session")
def demo_ids() -> dict[str, str]:
    """sample name -> invoice id"""
    return {s["name"]: s["invoice_id"] for s in samples.list_samples()}


@pytest.fixture(scope="session")
def truth() -> dict:
    ids = [s["invoice_id"] for s in samples.list_samples()]
    return samples.truth_map(ids)


@pytest.fixture()
def fake(truth):
    return llm.FakeLLM(truth)


@pytest.fixture()
def svc(conn, fake):
    return llm.LLMService(conn, fake)


@pytest.fixture(scope="session")
def risk_model():
    return model_mod.load_model()
