"""Exercise row handling without opening the private OCR archive."""
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType
import unittest

EVIDENCE = Path(__file__).resolve().parents[1] / "docflow_cpu_validation" / "evidence"


def cell(text="", page=0, y=None):
    return {"text": text, "page": page, "box": None if y is None else [10, y, 20, y + 5]}


def load(name):
    common = ModuleType("common")
    common.HERE = EVIDENCE
    common.read = lambda _: {"group": {"doc": "single"}}
    common.json, common.AD, common.REG = json, "ad", "reg"
    common.ROW, common.REGISTRY = ("sub_amount", "program_desc"), {}
    fields = ModuleType("fields")
    fields.val = cell
    fields.center = fields.match = fields.weight = None
    modules = {"common": common, "fields": fields}
    previous = {key: sys.modules.get(key) for key in modules}
    try:
        sys.modules.update(modules)
        return runpy.run_path(str(EVIDENCE / name))
    finally:
        for key, module in previous.items():
            if module is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = module


class EvidenceRows(unittest.TestCase):
    def test_other_page_and_unlocated_fields_cannot_be_overwritten(self):
        m = load("row_assignment.py")
        for occupied in (cell("B", 1, 900), cell("B", 0)):
            p = {"0:sub_amount": cell("10", 0, 100), "1:sub_amount": cell("20", 0, 900),
                 "0:program_desc": cell("A", 0, 900), "1:program_desc": occupied}
            for mode in m["MODES"]:
                result = m["regroup"](p, "test", {}, mode)
                self.assertEqual(m["signature"](p), m["signature"](result))

    def test_two_pages_cannot_claim_one_empty_slot(self):
        m = load("row_assignment.py")
        p = {"0:sub_amount": cell("10", 0, 100), "1:sub_amount": cell("20", 1, 100),
             "0:program_desc": cell("A", 0, 900), "1:program_desc": cell("B", 1, 900),
             "2:sub_amount": cell("30", 0, 900), "2:channel": cell("C", 1, 900)}
        result = m["regroup"](p, "test", {}, "layout_offsets")
        self.assertEqual(result["2:program_desc"]["text"], "A")
        self.assertEqual(m["signature"](p), m["signature"](result))

    def test_gold_rows_and_perfect_rows_use_same_seed_population(self):
        m = load("summarize.py")
        methods = {k for pair in m["modeset"](m["AD"]) for k in pair}
        score = dict(loss=0, perfect_rows=1, gold_rows=1, field_row_errors=dict.fromkeys(m["ROW"], 0))
        rows = [dict(id="doc", seed=i, scores=dict.fromkeys(methods, score),
                     changed_cells=dict.fromkeys(methods, 0), ms={"layout_offsets": 1}) for i in range(3)]
        result = m["summarise"](m["AD"], rows)["methods"]["baseline"]
        self.assertEqual((result["unique_gold_rows"], result["gold_rows"], result["perfect_rows"]), (1, 3, 3))
