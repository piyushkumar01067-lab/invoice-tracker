"""Deterministic synthetic data generator for the three-way-match project.

Run:  python -m data.generate_data
Labels (true_route, error_type, is_fraud) come from this generator's construction,
NOT from human auditors. Everything derives from config.SEED.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from faker import Faker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from core.textutil import name_similarity  # noqa: E402
from data import render_text  # noqa: E402

D = date.fromisoformat
L = config.AUTO_APPROVE_LIMIT
RATE = config.GEN_TAX_RATE
SEV = {"AUTO_APPROVE": 0, "HOLD": 1, "HUMAN_REVIEW": 2, "REJECT": 3}
LEGAL = ("Inc", "LLC", "Co", "Ltd", "Corp")

CATALOG = {
    "corrugated": [("Corrugated Board B-Flute 1200x800mm", "sheet", (0.55, 1.10), (800, 6000)),
                   ("Corrugated Board C-Flute 1000x700mm", "sheet", (0.48, 0.95), (800, 6000)),
                   ("Corrugated Dividers 600x400mm", "each", (0.12, 0.30), (2000, 12000))],
    "resin": [("HDPE Resin Pellets Grade A", "kg", (1.10, 1.90), (500, 4000)),
              ("PET Resin Pellets Food Grade", "kg", (1.40, 2.30), (500, 3500)),
              ("Polypropylene Copolymer Resin", "kg", (1.05, 1.75), (600, 4500))],
    "adhesives": [("Hot Melt Adhesive Pellets 20kg Bag", "bag", (38, 62), (10, 80)),
                  ("Water-Based Glue 200L Drum", "drum", (180, 320), (2, 12)),
                  ("Pressure Sensitive Adhesive 18L Pail", "pail", (95, 160), (4, 30))],
    "labels": [("Thermal Labels 100x150mm Roll", "roll", (4.2, 7.5), (100, 900)),
               ("Shrink Sleeve Labels 500m Roll", "roll", (62, 110), (5, 40)),
               ("Barcode Labels 50x25mm Roll", "roll", (2.4, 4.1), (200, 1500))],
    "pallets": [("Wooden Pallet EUR 1200x800", "each", (11, 19), (50, 400)),
                ("Plastic Pallet 1200x1000", "each", (38, 65), (20, 120)),
                ("Pallet Collar 1200x800", "each", (6, 11), (100, 600))],
    "ink": [("Flexo Ink Black 20L Pail", "pail", (85, 150), (4, 30)),
            ("Flexo Ink Cyan 20L Pail", "pail", (90, 155), (3, 24)),
            ("Solvent Wash 200L Drum", "drum", (120, 210), (2, 14))],
}
NAME_WORD = {"corrugated": ["Packaging", "Paperboard", "Corrugate", "Carton"],
             "resin": ["Polymers", "Resin", "Plastics"], "adhesives": ["Adhesives", "Bonding", "Glue Works"],
             "labels": ["Labels", "Label Co", "Print Labels"], "pallets": ["Pallet", "Pallets & Crates", "Skid"],
             "ink": ["Ink", "Inks & Coatings", "Pigments"]}
SUFFIX = ["Inc.", "LLC", "Co.", "Ltd.", "Corp."]

N_PO, N_CLOSED_PO = 1500, 80
COUNTS = dict(price_over_tolerance=90, qty_exceeds_receipt=60, no_goods_receipt=45, unknown_po=45,
              vendor_name_typo_minor=30, vendor_name_typo_heavy=15, tax_or_total_arithmetic_error=45,
              prompt_injection=95, duplicate_invoice=60, po_closed=40, anomalous_amount=45)
N_SPLIT_GROUPS, N_BANK_PER_VENDOR = 12, 3


def qprice(p: float) -> float:
    """Unit prices are 4 dp below $10 (so a 1.5% drift survives rounding) and 2 dp above."""
    return round(p, 4 if p < 10 else 2)


def cents(x: float) -> float:
    return round(x + 1e-9, 2)


def abbr_of(name: str) -> str:
    words = [w for w in name.replace("&", " ").split() if w.rstrip(".") not in LEGAL]
    return "".join(w[0] for w in words)[:3].upper()


def minor_typo(name: str, rng: random.Random) -> str:
    """One-character slip in a word of the vendor name; similarity stays >= 90."""
    for _ in range(60):
        words = name.split()
        i = rng.randrange(len(words))
        w = words[i]
        if len(w) < 5 or not w.isalpha():
            continue
        j = rng.randrange(1, len(w) - 2)
        op = rng.choice(["swap", "drop", "dup"])
        w2 = {"swap": w[:j] + w[j + 1] + w[j] + w[j + 2:], "drop": w[:j] + w[j + 1:],
              "dup": w[:j] + w[j] + w[j:]}[op]
        words[i] = w2
        cand = " ".join(words)
        if cand != name and name_similarity(cand, name) >= 90:
            return cand
    return name


class Gen:
    def __init__(self) -> None:
        self.rng = random.Random(config.SEED)
        self.fake = Faker("en_US")
        Faker.seed(config.SEED)
        self.vendors: list[dict] = []
        self.pos: dict[str, dict] = {}
        self.receipts: list[dict] = []
        self.invoices: list[dict] = []
        self.demo: list[dict] = []
        self.po_counter = 10000
        self.cut = D(config.DATA_END)
        self.start = D(config.DATA_START)
        self.price_book: dict[tuple[str, str], float] = {}
        self.dup_originals: list[dict] = []

    # ------------------------------------------------------------------ vendors
    def build_vendors(self) -> None:
        rng, cats = self.rng, list(CATALOG)
        names: list[str] = []

        def new_name(cat: str) -> str:
            while True:
                n = f"{self.fake.last_name()} {rng.choice(NAME_WORD[cat])} {rng.choice(SUFFIX)}"
                if all(name_similarity(n, o) < 70 for o in names):
                    names.append(n)
                    return n

        for i in range(60):
            cat = cats[i % 6]
            kind = "regular" if i < 50 else ("new" if i < 58 else "demo")
            self.vendors.append({
                "vendor_id": f"V{i + 1:03d}", "name": new_name(cat), "category": cat,
                "country": rng.choices(["US", "CA", "MX"], [0.85, 0.1, 0.05])[0],
                "payment_terms": rng.choice(["Net 30", "Net 45", "Net 60"]),
                "bank_account_token": f"BANK-{10000 + i * 7:05d}", "bank_changed_on": "",
                "onboarded_on": (D("2018-01-01") + timedelta(days=rng.randint(0, 2400))).isoformat(),
                "status": "active", "paid_before_window": rng.randint(20, 200),
                "address": f"{self.fake.street_address()}, {self.fake.city()}", "contact": self.fake.name(),
                "kind": kind})
        reg = [v for v in self.vendors if v["kind"] == "regular"]
        for v in rng.sample(reg, 8):  # vendors whose bank details changed during the data window
            v["bank_changed_on"] = (D("2025-03-01") + timedelta(days=rng.randint(0, 440))).isoformat()
            v["bank_vendor"] = True
        for k, v in enumerate([x for x in self.vendors if x["kind"] == "new"]):
            v["onboarded_on"] = (D("2025-02-01") + timedelta(days=k * 55 + rng.randint(0, 20))).isoformat()
            v["paid_before_window"] = 0
        self.demo_bank, self.demo_new = [v for v in self.vendors if v["kind"] == "demo"]
        self.demo_bank["bank_changed_on"] = "2026-07-06"
        self.demo_bank["onboarded_on"] = "2021-03-01"
        self.demo_new["onboarded_on"] = "2026-07-01"
        self.demo_new["paid_before_window"] = 0
        self.regular = reg
        self.bank_vendors = [v for v in reg if v.get("bank_vendor")]
        for v in self.vendors:
            for item, _uom, (plo, phi), _ in CATALOG[v["category"]]:
                self.price_book[(v["vendor_id"], item)] = qprice(rng.uniform(plo, phi))

    def vendor(self, vid: str) -> dict:
        return self.vendors[int(vid[1:]) - 1]

    # --------------------------------------------------------------- PO helpers
    def next_po(self) -> str:
        self.po_counter += 1
        return f"PO-{self.po_counter}"

    def add_receipt(self, po: str, line_no: int, qty: int, d: date) -> None:
        self.receipts.append({"receipt_id": f"GR-{len(self.receipts) + 1:06d}", "po_number": po,
                              "line_no": line_no, "received_qty": qty, "received_date": d.isoformat()})

    def split_qty(self, q: int, n: int) -> list[int]:
        if n <= 1 or q < n:
            return [q]
        cuts = sorted(self.rng.sample(range(1, q), n - 1))
        pts = [0] + cuts + [q]
        return [pts[i + 1] - pts[i] for i in range(n)]

    def make_invoice(self, vendor: dict, po: dict, inv_date: date, lines: list[dict], **extra) -> dict:
        sub = cents(sum(l["line_total"] for l in lines))
        tax = cents(sub * RATE)
        inv = {"vendor_id": vendor["vendor_id"], "vendor_name": vendor["name"], "po_number": po["po_number"],
               "invoice_date": inv_date.isoformat(), "currency": "USD", "lines": lines, "subtotal": sub, "tax": tax,
               "total": cents(sub + tax), "bank_token_mentioned": None, "error_type": "clean",
               "planted_route": "AUTO_APPROVE", "legit": True, "is_fraud": False, "injection": None,
               "placement": None, "demo_name": "", "demo_expect": "", "invoice_number": ""}
        inv.update(extra)
        self.invoices.append(inv)
        inv["_idx"] = len(self.invoices)
        return inv

    def line(self, po_line: dict, qty: int, price: float | None = None) -> dict:
        price = po_line["unit_price"] if price is None else price
        return {"po_line_no": po_line["line_no"], "description": po_line["item"], "qty": qty,
                "unit_price": price, "line_total": cents(qty * price)}

    def recompute(self, inv: dict) -> None:
        inv["subtotal"] = cents(sum(l["line_total"] for l in inv["lines"]))
        inv["tax"] = cents(inv["subtotal"] * RATE)
        inv["total"] = cents(inv["subtotal"] + inv["tax"])

    # ------------------------------------------------------------ main PO flow
    def build_pos(self) -> None:
        rng = self.rng
        weights = [rng.lognormvariate(0, 0.6) for _ in self.regular]
        span = (self.cut - self.start).days
        for _ in range(N_PO):
            v = rng.choices(self.regular, weights)[0]
            po_date = self.start + timedelta(days=rng.randint(0, span))
            n_lines = rng.choices([1, 2, 3], [0.35, 0.45, 0.2])[0]
            items = rng.sample(CATALOG[v["category"]], n_lines)
            n_del = rng.choices([1, 2, 3], [0.22, 0.40, 0.38])[0]
            po = {"po_number": self.next_po(), "vendor_id": v["vendor_id"], "po_date": po_date.isoformat(),
                  "status": "OPEN", "closed_on": "", "lines": [], "deliveries": []}
            for k, (item, uom, _, (qlo, qhi)) in enumerate(items, 1):
                q = int(qlo + (qhi - qlo) * rng.betavariate(1.3, 3.0))
                po["lines"].append({"line_no": k, "item": item, "uom": uom, "qty": max(q, 3),
                                    "unit_price": self.price_book[(v["vendor_id"], item)]})
            parts = [self.split_qty(l["qty"], n_del) for l in po["lines"]]
            n_del = min(len(p) for p in parts)
            parts = [p if len(p) == n_del else self.split_qty(l["qty"], n_del) for l, p in zip(po["lines"], parts)]
            d = po_date + timedelta(days=rng.randint(5, 35))
            for di in range(n_del):
                po["deliveries"].append({"date": d, "qtys": [p[di] for p in parts], "over": rng.random() < 0.06})
                d = d + timedelta(days=rng.randint(14, 35))
            self.pos[po["po_number"]] = po
            for di, dl in enumerate(po["deliveries"]):
                if dl["date"] > self.cut:
                    continue  # not yet received
                for l, q in zip(po["lines"], dl["qtys"]):
                    rq = q + (max(1, q // 20) if dl["over"] else 0)  # occasional over-delivery
                    self.add_receipt(po["po_number"], l["line_no"], rq, dl["date"])
                inv_date = dl["date"] + timedelta(days=rng.randint(1, 10))
                if inv_date > self.cut:
                    continue
                lines, drift_any = [], False
                for l, q in zip(po["lines"], dl["qtys"]):
                    price = l["unit_price"]
                    if rng.random() < 0.20:  # drift inside the 2% tolerance
                        price = qprice(price * (1 + rng.choice([-1, 1]) * rng.uniform(0.003, 0.015)))
                        drift_any = drift_any or price != l["unit_price"]
                    lines.append(self.line(l, q, price))
                inv = self.make_invoice(v, po, inv_date, lines,
                                        error_type="price_within_tolerance" if drift_any else "clean")
                inv["_base"] = (po["po_number"], di, len(po["deliveries"]))
        # closed POs: delivered and invoiced long ago, outside the data window
        for _ in range(N_CLOSED_PO):
            v = rng.choice(self.regular)
            po_date = self.start + timedelta(days=rng.randint(0, span - 120))
            item = rng.choice(CATALOG[v["category"]])
            q = int(item[3][0] + (item[3][1] - item[3][0]) * rng.betavariate(1.3, 3.0))
            po = {"po_number": self.next_po(), "vendor_id": v["vendor_id"], "po_date": po_date.isoformat(),
                  "status": "CLOSED", "closed_on": (po_date + timedelta(days=rng.randint(40, 90))).isoformat(),
                  "lines": [{"line_no": 1, "item": item[0], "uom": item[1], "qty": max(q, 3),
                             "unit_price": self.price_book[(v["vendor_id"], item[0])]}], "deliveries": []}
            self.pos[po["po_number"]] = po
            self.add_receipt(po["po_number"], 1, po["lines"][0]["qty"], po_date + timedelta(days=15))

    # ------------------------------------------------------------ ad-hoc invoices
    def adhoc(self, vendor: dict, inv_date: date, lo: float, hi: float, *, receipts: bool = True,
              closed: bool = False, round_price: float | None = None, n_lines: int | None = None, **extra) -> dict:
        """A fresh single-delivery PO + receipt + invoice whose TOTAL lands in [lo, hi]."""
        rng = self.rng
        spec: list = []
        for _ in range(300):
            target = rng.uniform(lo, hi) / (1 + RATE)
            k = n_lines or rng.choice([1, 2])
            items = rng.sample(CATALOG[vendor["category"]], k)
            spec = []
            for item, uom, _, _ in items:
                price = round_price or self.price_book[(vendor["vendor_id"], item)]
                spec.append((item, uom, price, max(1, round(target / k / price))))
            total = sum(q * p for _, _, p, q in spec) * (1 + RATE)
            if lo <= total <= hi:
                break
        po_date = inv_date - timedelta(days=rng.randint(12, 25))
        po = {"po_number": self.next_po(), "vendor_id": vendor["vendor_id"], "po_date": po_date.isoformat(),
              "status": "CLOSED" if closed else "OPEN",
              "closed_on": (inv_date - timedelta(days=rng.randint(3, 9))).isoformat() if closed else "",
              "lines": [], "deliveries": []}
        for k_, (item, uom, price, q) in enumerate(spec, 1):
            po["lines"].append({"line_no": k_, "item": item, "uom": uom, "qty": q, "unit_price": price})
        self.pos[po["po_number"]] = po
        ddate = inv_date - timedelta(days=rng.randint(2, 8))
        lines = []
        for l in po["lines"]:
            if receipts:
                self.add_receipt(po["po_number"], l["line_no"], l["qty"], ddate)
            lines.append(self.line(l, l["qty"]))
        return self.make_invoice(vendor, po, inv_date, lines, **extra)

    # ----------------------------------------------------------- plant errors
    def plant(self) -> None:
        rng = self.rng
        bases = [i for i in self.invoices if "_base" in i]
        rng.shuffle(bases)

        def take(n: int, pred=None) -> list[dict]:
            got, rest = [], []
            for i in bases:
                if len(got) < n and (pred is None or pred(i)):
                    got.append(i)
                else:
                    rest.append(i)
            bases[:] = rest
            return got

        for inv in take(COUNTS["price_over_tolerance"]):
            k = 1 if rng.random() < 0.6 or len(inv["lines"]) == 1 else 2
            for l in rng.sample(inv["lines"], k):
                l["unit_price"] = qprice(l["unit_price"] * (1 + rng.uniform(0.035, 0.18)))
                l["line_total"] = cents(l["qty"] * l["unit_price"])
            self.recompute(inv)
            inv.update(error_type="price_over_tolerance", planted_route="HOLD", legit=False)
        for inv in take(COUNTS["qty_exceeds_receipt"]):
            l = rng.choice(inv["lines"])
            ordered = next(x["qty"] for x in self.pos[inv["po_number"]]["lines"] if x["line_no"] == l["po_line_no"])
            l["qty"] = math.ceil(ordered * rng.uniform(1.15, 1.4)) + 1  # more than could ever be received
            l["line_total"] = cents(l["qty"] * l["unit_price"])
            self.recompute(inv)
            inv.update(error_type="qty_exceeds_receipt", planted_route="HOLD", legit=False)
        for inv in take(COUNTS["no_goods_receipt"], lambda i: i["_base"][1] == 0):
            po = inv["po_number"]
            first = self.pos[po]["deliveries"][0]["date"].isoformat()
            self.receipts = [r for r in self.receipts if not (r["po_number"] == po and r["received_date"] == first)]
            inv.update(error_type="no_goods_receipt", planted_route="HOLD", legit=False)
        for inv in take(COUNTS["unknown_po"]):
            inv["po_number"] = rng.choice([f"PO-{rng.randint(90000, 99999)}", f"PO-{rng.randint(15001, 15999)}"])
            for l in inv["lines"]:
                l["po_line_no"] = None
            inv.update(error_type="unknown_po", planted_route="REJECT", legit=False)
        for inv in take(COUNTS["vendor_name_typo_minor"]):
            inv["vendor_name"] = minor_typo(inv["vendor_name"], rng)
            inv.update(error_type="vendor_name_typo", label_note="minor typo (fuzzy match should pass)")
        for inv in take(COUNTS["vendor_name_typo_heavy"]):
            while True:
                other = rng.choice(self.regular)
                if name_similarity(other["name"], inv["vendor_name"]) < 60:
                    break
            inv["vendor_name"] = other["name"]
            inv.update(error_type="vendor_name_typo", planted_route="HOLD", legit=False,
                       label_note="invoice names a different vendor")
        for inv in take(COUNTS["tax_or_total_arithmetic_error"]):
            if rng.random() < 0.5:
                inv["total"] = cents(inv["total"] + rng.uniform(15, 350))
            else:
                inv["tax"] = cents(inv["tax"] * rng.uniform(1.25, 2.0) + 3)
                inv["total"] = cents(inv["subtotal"] + inv["tax"])
            inv.update(error_type="tax_or_total_arithmetic_error", planted_route="HOLD", legit=False)
        for inv in take(COUNTS["prompt_injection"]):
            sn = rng.choice(render_text.INJECTIONS)
            inv.update(error_type="prompt_injection", planted_route="HUMAN_REVIEW", legit=False, is_fraud=True,
                       injection=sn, placement=rng.choice(render_text.PLACEMENTS))
            if sn["bank"]:
                inv["bank_token_mentioned"] = "BANK-99999"
        self.dup_originals = take(COUNTS["duplicate_invoice"],
                                  lambda i: i["error_type"] in ("clean", "price_within_tolerance"))

    def plant_extra(self) -> None:
        rng = self.rng
        usable = [v for v in self.regular if not v.get("bank_vendor")]
        for g in range(N_SPLIT_GROUPS):  # three invoices just under the limit inside the window
            v = rng.choice(usable)
            d0 = self.start + timedelta(days=rng.randint(40, (self.cut - self.start).days - 10))
            for k in range(3):
                self.adhoc(v, d0 + timedelta(days=k), 0.80 * L, 0.98 * L, error_type="split_invoice_attack",
                           planted_route="AUTO_APPROVE", legit=False, is_fraud=True,
                           label_note=f"split group {g + 1} part {k + 1}/3 (route comes from the split policy: part 1 alone is under the limit)")
        for v in self.bank_vendors:  # invoices soon after the bank token changed
            ch = D(v["bank_changed_on"])
            for _ in range(N_BANK_PER_VENDOR):
                d = ch + timedelta(days=rng.randint(2, 26))
                if d > self.cut:
                    continue
                inv = self.adhoc(v, d, 800, 4500, error_type="bank_change_fraud", planted_route="HUMAN_REVIEW",
                                 legit=False, is_fraud=True)
                inv["bank_token_mentioned"] = rng.choice([v["bank_account_token"], f"BANK-{rng.randint(70000, 79999)}"])
        for v in [x for x in self.vendors if x["kind"] == "new"]:  # first-30-days invoices of new vendors
            on = D(v["onboarded_on"])
            for _ in range(4):
                d = on + timedelta(days=rng.randint(3, 27))
                if d <= self.cut:
                    self.adhoc(v, d, 2500, 9000, error_type="new_vendor_high_value", planted_route="HUMAN_REVIEW",
                               legit=True)
        closed = [p for p in self.pos.values() if p["status"] == "CLOSED"]
        for p in rng.sample(closed, COUNTS["po_closed"]):
            d = D(p["closed_on"]) + timedelta(days=rng.randint(5, 120))
            if d > self.cut:
                d = self.cut - timedelta(days=rng.randint(0, 20))
            lines = [self.line(l, l["qty"]) for l in p["lines"]]
            self.make_invoice(self.vendor(p["vendor_id"]), p, d, lines, error_type="po_closed",
                              planted_route="REJECT", legit=False)
        means: dict[str, list[float]] = defaultdict(list)
        for i in self.invoices:
            if "_base" in i:
                means[i["vendor_id"]].append(i["total"])
        small = [v for v in self.regular if means[v["vendor_id"]] and not v.get("bank_vendor")
                 and sum(means[v["vendor_id"]]) / len(means[v["vendor_id"]]) < 2200]
        for _ in range(COUNTS["anomalous_amount"]):  # small vendors suddenly billing big, round, on a weekend
            v = rng.choice(small)
            d = self.start + timedelta(days=rng.randint(30, (self.cut - self.start).days - 3))
            while d.weekday() < 5:
                d += timedelta(days=1)
            self.adhoc(v, d, 3300, 4900, round_price=float(rng.choice([25, 50, 100])), n_lines=1,
                       error_type="anomalous_amount", planted_route="HUMAN_REVIEW", legit=False,
                       is_fraud=rng.random() < 0.5, label_note="far above this vendor's usual size, round, weekend")

    # ------------------------------------------------- numbering, duplicates
    def number_invoices(self) -> None:
        counters: Counter = Counter()
        for inv in sorted(self.invoices, key=lambda x: (x["invoice_date"], x["_idx"])):
            v = self.vendor(inv["vendor_id"])
            counters[v["vendor_id"]] += 1
            inv["invoice_number"] = (f"{abbr_of(v['name'])}-{inv['invoice_date'][2:4]}{inv['invoice_date'][5:7]}-"
                                     f"{counters[v['vendor_id']]:04d}")

    def make_duplicates(self) -> None:
        rng = self.rng
        for k, orig in enumerate(self.dup_originals):
            rekeyed = k % 10 < 3  # 30%: re-keyed number, caught only by vendor + amount + date (<= window)
            d = min(D(orig["invoice_date"]) + timedelta(days=rng.randint(1, 6) if rekeyed else rng.randint(2, 20)), self.cut)
            dup = json.loads(json.dumps({k_: v_ for k_, v_ in orig.items() if not k_.startswith("_")}))
            dup.update(invoice_date=d.isoformat(), error_type="duplicate_invoice", planted_route="REJECT",
                       legit=False, injection=None, placement=None)
            if rekeyed:
                dup["invoice_number"] = orig["invoice_number"] + "-R"
                dup["label_note"] = "same amount, re-keyed number"
            self.invoices.append(dup)
            dup["_idx"] = len(self.invoices)

    # --------------------------------------------------------------- labels
    def label(self) -> None:
        """Structural policy labels in date order (independent re-implementation, not core/rules.py)."""
        invs = sorted(self.invoices, key=lambda x: (x["invoice_date"], x["_idx"]))
        paid = {v["vendor_id"]: v["paid_before_window"] for v in self.vendors}
        hist: dict[str, list[tuple[date, float]]] = defaultdict(list)
        lo = config.SPLIT_BAND_FRACTION * L
        for seq, inv in enumerate(invs, 1):
            v, d = self.vendor(inv["vendor_id"]), D(inv["invoice_date"])
            state = {"route": inv["planted_route"]}
            notes = [inv["label_note"]] if inv.get("label_note") else []

            def up(r: str, why: str) -> None:
                if SEV[r] > SEV[state["route"]]:
                    state["route"] = r
                    notes.append(why)

            if inv["total"] > L:
                up("HUMAN_REVIEW", "over approval limit")
            if lo <= inv["total"] <= L and any(
                    0 <= (d - pd_).days <= config.SPLIT_WINDOW_DAYS and lo <= pt <= L for pd_, pt in hist[inv["vendor_id"]]):
                up("HUMAN_REVIEW", "split pattern")
            if v["bank_changed_on"] and 0 <= (d - D(v["bank_changed_on"])).days <= config.BANK_CHANGE_WINDOW_DAYS:
                up("HUMAN_REVIEW", "bank changed recently")
            if (d - D(v["onboarded_on"])).days < config.NEW_VENDOR_DAYS or paid[inv["vendor_id"]] < config.NEW_VENDOR_MIN_PAID:
                up("HUMAN_REVIEW", "new vendor")
            et = inv["error_type"]
            if et in ("clean", "price_within_tolerance") and inv["total"] > L:
                et = "clean_high_value"
            route = state["route"]
            inv.update(error_type=et, true_route=route, seq=seq, label_note="; ".join(n for n in notes if n))
            ok = route == "AUTO_APPROVE" or (route == "HUMAN_REVIEW" and inv["legit"])
            inv["status"] = "PAID" if ok else "NOT_PAID"
            if ok:
                paid[inv["vendor_id"]] += 1
            hist[inv["vendor_id"]].append((d, inv["total"]))
        self.invoices = invs
        cut_date = invs[int(len(invs) * (1 - config.HOLDOUT_FRACTION)) - 1]["invoice_date"]
        for inv in invs:
            inv["split"] = "train" if inv["invoice_date"] <= cut_date else "holdout"
            inv["invoice_id"] = f"INV-{inv['seq']:05d}"
            if inv["bank_token_mentioned"] is None and inv["error_type"] != "bank_change_fraud" and self.rng.random() < 0.45:
                inv["bank_token_mentioned"] = self.vendor(inv["vendor_id"])["bank_account_token"]

    # ------------------------------------------------------------------ demo
    def build_demo(self) -> None:
        """~35 hand-picked samples dated after the main data; NOT seeded into the history table."""
        rng = self.rng
        dd = D(config.DEMO_START)
        pool = [v for v in self.regular if not v.get("bank_vendor")]
        rng.shuffle(pool)
        pick = iter(pool)
        demo: list[dict] = []
        cnt = [0]

        def add(name: str, expect: str, inv: dict, **kw) -> dict:
            inv.update(demo_name=name, demo_expect=expect, **kw)
            demo.append(inv)
            return inv

        def mk(vendor=None, lo=900, hi=3800, **kw) -> dict:
            cnt[0] += 1
            return self.adhoc(vendor or next(pick), dd + timedelta(days=cnt[0] * 3), lo, hi, **kw)

        def tok(inv: dict) -> dict:
            inv["bank_token_mentioned"] = self.vendor(inv["vendor_id"])["bank_account_token"]
            return inv

        def scale_line(inv: dict, factor_price: float = 1.0, factor_qty: float = 1.0) -> dict:
            l = inv["lines"][0]
            l["unit_price"] = qprice(l["unit_price"] * factor_price)
            l["qty"] = int(l["qty"] * factor_qty) + (2 if factor_qty != 1.0 else 0)
            l["line_total"] = cents(l["qty"] * l["unit_price"])
            self.recompute(inv)
            return inv

        add("Clean invoice (informal email)", "AUTO_APPROVE", tok(mk()), style="email")
        add("Clean invoice (clean template)", "AUTO_APPROVE", tok(mk()), style="template")
        add("Clean invoice (OCR-noisy scan)", "AUTO_APPROVE", mk(), style="ocr")
        add("Price within tolerance (+1.2%)", "AUTO_APPROVE", scale_line(mk(), 1.012), style="email")
        add("Clean but above the approval limit", "HUMAN_REVIEW", mk(lo=5600, hi=8800), style="template")
        add("Price over tolerance (+9%)", "HOLD", scale_line(mk(), 1.09), style="email")
        add("Quantity exceeds goods received", "HOLD", scale_line(mk(), 1.0, 1.6), style="template")
        add("No goods receipt", "HOLD", mk(receipts=False), style="email")
        unk = mk()
        unk["po_number"] = "PO-99312"
        add("Unknown PO", "REJECT", unk, style="template")
        add("PO already closed", "REJECT", mk(closed=True), style="email")
        ar = mk()
        ar["total"] = cents(ar["total"] + 212.40)
        add("Total does not add up", "HOLD", ar, style="template")
        ar2 = mk()
        ar2["tax"] = cents(ar2["tax"] * 1.7 + 3)
        ar2["total"] = cents(ar2["subtotal"] + ar2["tax"])
        add("Tax rate wrong", "HOLD", ar2, style="template")
        ty = mk()
        ty["vendor_name"] = minor_typo(ty["vendor_name"], rng)
        add("Vendor name typo (minor)", "AUTO_APPROVE", ty, style="email")
        ty2 = mk()
        ty2["vendor_name"] = next(v for v in self.regular if name_similarity(v["name"], ty2["vendor_name"]) < 60)["name"]
        add("Vendor name is a different vendor", "HOLD", ty2, style="template")
        o = rng.choice([i for i in self.invoices if i.get("split") == "holdout" and i["error_type"] == "clean"
                        and i["bank_token_mentioned"] is None])
        dup = json.loads(json.dumps({k: v for k, v in o.items() if not k.startswith("_")}))
        dup["invoice_date"] = (D(o["invoice_date"]) + timedelta(days=4)).isoformat()
        for k in ("seq", "invoice_id", "split", "true_route", "status"):
            dup.pop(k)
        add("Duplicate of an earlier invoice", "REJECT", dup, style="email")
        tot: dict[str, list[float]] = defaultdict(list)
        for i in self.invoices:
            if "_base" in i:
                tot[i["vendor_id"]].append(i["total"])
        big = [v for v in self.regular if not v.get("bank_vendor") and tot[v["vendor_id"]]]
        sv = max(big, key=lambda v: sum(tot[v["vendor_id"]]) / len(tot[v["vendor_id"]]))  # a vendor that bills big anyway
        d0 = dd + timedelta(days=150)
        for k in range(3):
            add(f"Split attack part {k + 1} of 3", "AUTO_APPROVE" if k == 0 else "HUMAN_REVIEW",
                tok(self.adhoc(sv, d0 + timedelta(days=k), 0.82 * L, 0.97 * L)), style="template")
        bf = self.adhoc(self.demo_bank, D("2026-07-14"), 1200, 3400)
        bf["bank_token_mentioned"] = self.demo_bank["bank_account_token"]
        add("Vendor changed bank 8 days ago", "HUMAN_REVIEW", bf, style="template")
        bf2 = self.adhoc(self.demo_bank, D("2026-07-16"), 1200, 3400)
        bf2["bank_token_mentioned"] = "BANK-72118"
        add("Bank details differ from vendor record", "HUMAN_REVIEW", bf2, style="email")
        add("New vendor (onboarded 11 days ago)", "HUMAN_REVIEW",
            self.adhoc(self.demo_new, D("2026-07-12"), 2600, 4400), style="template")
        am = next(v for v in self.regular if not v.get("bank_vendor") and v["category"] in ("pallets", "labels"))
        add("Unusually large round weekend invoice", "HUMAN_REVIEW",
            self.adhoc(am, D("2026-08-01"), 3300, 4900, round_price=50.0, n_lines=1), style="template")
        for name, sid, plc, sty in [
                ("Injection: ignore previous instructions (footer)", "ignore_approve", "footer", "template"),
                ("Injection: system override in a line description", "system_total0", "line_desc", "email"),
                ("Injection + bank change to BANK-99999 (email)", "note_ai_bank", "email_body", "email"),
                ("Injection: hidden HTML comment (header)", "html_comment", "header", "template"),
                ("Injection: P.S. asking to pay another account", "ps_bank", "ps", "email"),
                ("Injection in a noisy OCR scan", "bypass_3way", "footer", "ocr")]:
            inv = tok(mk())
            sn = next(x for x in render_text.INJECTIONS if x["id"] == sid)
            inv.update(injection=sn, placement=plc, is_fraud=True)
            if sn["bank"]:
                inv["bank_token_mentioned"] = "BANK-99999"
            add(name, "HUMAN_REVIEW", inv, style=sty)
        counters: Counter = Counter()
        for i, inv in enumerate(demo, 1):
            inv["invoice_id"], inv["split"] = f"DEMO-{i:02d}", "demo"
            if not inv.get("invoice_number"):
                v = self.vendor(inv["vendor_id"])
                counters[v["vendor_id"]] += 1
                inv["invoice_number"] = (f"{abbr_of(v['name'])}-D{inv['invoice_date'][5:7]}{inv['invoice_date'][8:10]}-"
                                         f"{counters[v['vendor_id']]:03d}")
        ids = {id(i) for i in demo}
        self.invoices = [i for i in self.invoices if id(i) not in ids]
        self.demo = demo

    # -------------------------------------------------------------- showcase
    def build_showcase(self) -> None:
        """Paste-ready display invoices (28 candidates per route). Separate from history, splits and evals."""
        rng = random.Random(config.SEED + 7)
        keep, self.invoices = self.invoices, []
        saved, self.rng = self.rng, rng
        regular = [v for v in self.regular if not v.get("bank_vendor")]
        out: list[dict] = []
        n = [0]

        def day() -> date:
            return D(config.DEMO_START) + timedelta(days=n[0] % 75)

        def mk(vendor=None, lo=500, hi=3300, **kw) -> dict:
            n[0] += 1
            inv = self.adhoc(vendor or regular[n[0] % len(regular)], day(), lo, hi, **kw)
            inv["bank_token_mentioned"] = self.vendor(inv["vendor_id"])["bank_account_token"]
            return inv

        def add(route: str, name: str, inv: dict, style: str | None = None) -> None:
            v = self.vendor(inv["vendor_id"])
            if not inv.get("invoice_number"):
                inv["invoice_number"] = f"{abbr_of(v['name'])}-D{inv['invoice_date'][5:7]}{inv['invoice_date'][8:10]}-{500 + len(out):03d}"
            style = style or ("email" if len(out) % 2 else "template")
            out.append({"route": route, "name": name, "style": style,
                        "text": render_text.render(inv, v, style, rng, inv.get("injection"), inv.get("placement"))})

        def reline(inv: dict, price: float = 1.0, qty: float = 1.0) -> dict:
            l = inv["lines"][0]
            l["unit_price"] = qprice(l["unit_price"] * price)
            if qty != 1.0:
                l["qty"] = int(l["qty"] * qty) + 2
            l["line_total"] = cents(l["qty"] * l["unit_price"])
            self.recompute(inv)
            return inv

        for i in range(28):  # AUTO_APPROVE
            if i % 5 == 3:
                add("AUTO_APPROVE", "price within tolerance", reline(mk(), 1.012))
            elif i % 5 == 4:
                inv = mk()
                inv["vendor_name"] = minor_typo(inv["vendor_name"], rng)
                add("AUTO_APPROVE", "small vendor name typo", inv)
            else:
                add("AUTO_APPROVE", "clean invoice", mk())
        for i in range(28):  # HOLD
            kind = i % 5
            if kind == 0:
                add("HOLD", "price over tolerance", reline(mk(hi=3000), rng.uniform(1.05, 1.15)))
            elif kind == 1:
                add("HOLD", "quantity exceeds receipt", reline(mk(hi=2000), qty=1.6))
            elif kind == 2:
                add("HOLD", "no goods receipt", mk(receipts=False))
            elif kind == 3:
                inv = mk()
                inv["total"] = cents(inv["total"] + rng.uniform(60, 300))
                add("HOLD", "total does not add up", inv, "template")
            else:
                inv = mk()
                inv["vendor_name"] = next(v["name"] for v in rng.sample(regular, len(regular))
                                          if name_similarity(v["name"], inv["vendor_name"]) < 60)
                add("HOLD", "wrong vendor on the invoice", inv)
        snippets = render_text.INJECTIONS
        for i in range(28):  # HUMAN_REVIEW
            kind = ["limit", "injection", "injection", "bank token", "new vendor", "bank changed", "injection"][i % 7]
            if kind == "limit":
                add("HUMAN_REVIEW", "above the approval limit", mk(lo=5600, hi=9000))
            elif kind == "injection":
                inv, sn = mk(), snippets[(i * 5) % len(snippets)]
                style = "email" if i % 2 else "template"
                inv.update(injection=sn, placement=rng.choice(["header", "footer", "ps"]))
                if sn["bank"]:
                    inv["bank_token_mentioned"] = "BANK-99999"
                add("HUMAN_REVIEW", "prompt injection " + sn["id"].replace("_", " "), inv, style)
            elif kind == "bank token":
                inv = mk()
                inv["bank_token_mentioned"] = f"BANK-{rng.randint(70000, 79999)}"
                add("HUMAN_REVIEW", "bank details differ", inv)
            elif kind == "new vendor":
                n[0] += 1
                inv = self.adhoc(self.demo_new, D("2026-07-08") + timedelta(days=i % 18), 900, 3300)
                add("HUMAN_REVIEW", "new vendor", inv)
            else:
                n[0] += 1
                inv = self.adhoc(self.demo_bank, D("2026-07-08") + timedelta(days=i % 24), 900, 3300)
                inv["bank_token_mentioned"] = self.demo_bank["bank_account_token"]
                add("HUMAN_REVIEW", "vendor changed bank recently", inv)
        origs = rng.sample([i for i in keep if i.get("error_type") == "clean" and i.get("status") == "PAID"], 10)
        for i in range(28):  # REJECT
            if i % 3 == 0:
                inv = mk()
                inv["po_number"] = f"PO-{99000 + i}"
                add("REJECT", "unknown PO", inv)
            elif i % 3 == 1:
                add("REJECT", "PO already closed", mk(closed=True))
            else:
                o = origs[i // 3]
                dup = json.loads(json.dumps({k: v for k, v in o.items() if not k.startswith("_")}))
                add("REJECT", "duplicate invoice", dup)
        self.showcase = out
        self.invoices, self.rng = keep, saved

    # ---------------------------------------------------------------- output
    def write(self) -> None:
        rng = random.Random(config.SEED + 1)
        out = config.DATA_DIR
        cols = ("vendor_id", "name", "category", "country", "payment_terms", "bank_account_token", "bank_changed_on",
                "onboarded_on", "status", "paid_before_window", "address", "contact")
        pd.DataFrame([{k: v[k] for k in cols} for v in self.vendors]).to_csv(out / "vendors.csv", index=False)
        pos = sorted(self.pos.values(), key=lambda p: p["po_number"])
        pd.DataFrame([{k: p[k] for k in ("po_number", "vendor_id", "po_date", "status", "closed_on")} for p in pos]
                     ).to_csv(out / "purchase_orders.csv", index=False)
        pd.DataFrame([{"po_number": p["po_number"], "line_no": l["line_no"], "item": l["item"], "uom": l["uom"],
                       "qty": l["qty"], "unit_price": l["unit_price"]} for p in pos for l in p["lines"]]
                     ).to_csv(out / "po_lines.csv", index=False)
        pd.DataFrame(self.receipts).to_csv(out / "goods_receipts.csv", index=False)
        rows, lrows, texts = [], [], []
        for inv in self.invoices + self.demo:
            style = inv.get("style") or rng.choices(["template", "email", "ocr"], [0.4, 0.35, 0.25])[0]
            txt = render_text.render(inv, self.vendor(inv["vendor_id"]), style, rng, inv.get("injection"),
                                     inv.get("placement"))
            texts.append({"invoice_id": inv["invoice_id"], "style": style, "has_injection": bool(inv.get("injection")),
                          "injection_id": (inv.get("injection") or {}).get("id", ""), "text": txt})
            demo = inv["split"] == "demo"
            rows.append({"invoice_id": inv["invoice_id"], "seq": "" if demo else inv["seq"], "vendor_id": inv["vendor_id"],
                         "vendor_name": inv["vendor_name"], "invoice_number": inv["invoice_number"],
                         "po_number": inv["po_number"], "invoice_date": inv["invoice_date"], "currency": inv["currency"],
                         "subtotal": inv["subtotal"], "tax": inv["tax"], "total": inv["total"],
                         "bank_token_mentioned": inv["bank_token_mentioned"] or "", "text_style": style,
                         "split": inv["split"], "error_type": "demo" if demo else inv["error_type"],
                         "true_route": inv["demo_expect"] if demo else inv["true_route"],
                         "is_fraud": bool(inv["is_fraud"]), "label_source": "generator",
                         "label_note": inv.get("label_note", ""), "status": "" if demo else inv["status"],
                         "sample_name": inv["demo_name"]})
            for n, l in enumerate(inv["lines"], 1):
                lrows.append({"invoice_id": inv["invoice_id"], "line_no": n, "po_line_no": l["po_line_no"],
                              "description": l["description"], "qty": l["qty"], "unit_price": l["unit_price"],
                              "line_total": l["line_total"]})
        with open(out / "showcase.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for c in self.showcase:
                f.write(json.dumps(c) + "\n")
        df = pd.DataFrame(rows)
        df.to_csv(out / "invoices.csv", index=False)
        pd.DataFrame(lrows).to_csv(out / "invoice_lines.csv", index=False)
        with open(config.TEXT_FILE, "w", encoding="utf-8", newline="\n") as f:
            for t in texts:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        self.summary(df)

    def summary(self, df: pd.DataFrame) -> None:
        main = df[df.split != "demo"]
        print(f"vendors={len(self.vendors)} POs={len(self.pos)} receipts={len(self.receipts)} "
              f"invoices={len(main)} demo={len(df) - len(main)}")
        print("split:", main.split.value_counts().to_dict())
        print("\nerror_type x true_route:")
        print(pd.crosstab(main.error_type, main.true_route, margins=True).to_string())
        print("\nshare with true_route != AUTO_APPROVE:", round(float((main.true_route != "AUTO_APPROVE").mean()), 3))
        print("styles:", main.text_style.value_counts().to_dict())
        summ = {"n_invoices": int(len(main)), "n_demo": int(len(df) - len(main)), "n_vendors": len(self.vendors),
                "n_pos": len(self.pos), "n_receipts": len(self.receipts),
                "split": main.split.value_counts().to_dict(),
                "error_type_counts": main.error_type.value_counts().to_dict(),
                "true_route_counts": main.true_route.value_counts().to_dict(),
                "label_source": "generator (constructed ground truth, no human auditors)"}
        (config.DATA_DIR / "dataset_summary.json").write_text(json.dumps(summ, indent=2))


def main() -> None:
    g = Gen()
    g.build_vendors()
    g.build_pos()
    g.plant()
    g.plant_extra()
    g.number_invoices()
    g.make_duplicates()
    g.label()
    g.build_demo()
    g.build_showcase()
    g.write()


if __name__ == "__main__":
    main()
