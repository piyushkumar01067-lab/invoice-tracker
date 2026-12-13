"""Write testcases/<ROUTE>/*.txt: 20 paste-ready invoices per route, each verified through the pipeline.

Run: python -m eval.make_testcases   (after data.generate_data). Each candidate is checked in OFFLINE mode on a
fresh database, so every file gives its expected route no matter which order you paste them in.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import config
from core import db, model as M, pipeline
from core.llm import LLMService
from core.offline import OfflineExtractor

OUT = config.ROOT / "testcases"
PER_ROUTE = 20
FOLDERS = {"AUTO_APPROVE": "1_AUTO_APPROVE", "HOLD": "2_HOLD", "HUMAN_REVIEW": "3_HUMAN_REVIEW", "REJECT": "4_REJECT"}


def run(template: Path, text: str, model):
    """Decide one text on its own fresh copy of the seeded database."""
    p = template.with_name("case.sqlite")
    shutil.copy(template, p)
    conn = db.connect(p)
    try:
        return pipeline.process_text(conn, LLMService(conn, OfflineExtractor()), text, model)
    finally:
        conn.close()


def main() -> None:
    template = Path(tempfile.mkdtemp()) / "template.sqlite"
    db.ensure_seeded(template).close()
    model = M.load_model()
    cands = [json.loads(l) for l in (config.DATA_DIR / "showcase.jsonl").read_text(encoding="utf-8").splitlines()]
    shutil.rmtree(OUT, ignore_errors=True)
    index = ["# Paste-ready test cases", "",
             "Open a file, select all, copy, then in the app: **Submit an invoice -> Paste text -> Process invoice**.",
             "Reset the demo database (Settings) before pasting the same file again, or it counts as a duplicate.",
             "Expected results were verified in OFFLINE mode; a LIVE or LOCAL model can read a field differently.", ""]
    for route, folder in FOLDERS.items():
        (OUT / folder).mkdir(parents=True)
        index += [f"## {route}", "", "| file | scenario | expected reason codes | Pass / Fail |", "|---|---|---|---|"]
        n = 0
        for c in (x for x in cands if x["route"] == route):
            if n == PER_ROUTE:
                break
            r = run(template, c["text"], model)
            if r.status != "decided" or r.decision.route != route:
                continue
            n += 1
            name = f"{n:02d}_{c['name'].lower().replace(' ', '_')}.txt"
            (OUT / folder / name).write_text(c["text"] + "\n", encoding="utf-8")
            codes = ", ".join(sorted({x.code for x in r.decision.reasons})) or "none"
            index.append(f"| {folder}/{name} | {c['name']} | {codes} | |")
        index.append("")
        print(f"{route}: {n} files")
    (OUT / "INDEX.md").write_text("\n".join(index), encoding="utf-8")


if __name__ == "__main__":
    main()
