#!/usr/bin/env python3
"""
web_browser/make_reference.py  --  Python answers for the browser page's self-test

Writes web_browser/reference.json with what the Python side produces for the same bundle:
  tokens     token ids from the `tokenizers` library for every eval / test command, every option
             text, and odd strings (double spaces, leading / trailing spaces, emoji, tabs, accents)
  sequences  the full laya input (ids + mask positions) for some (command, question) pairs
  decisions  runtime.CarAssistant (INT8 ONNX, margin gate) on every eval command (eval_commands, eval_heldout and
             the phrase-family sets)

With --model and a one-pass export (onepass.py) the decisions come from onepass.Runner on every eval_*.tsv, and there
are no sequences: that model reads no questions.

Open the page with ?selftest to run the same inputs in the browser and see any difference.
Re-run this after changing the model, the tokenizer or car_questions.json.

Usage:
  python web_browser/make_reference.py                             # export/
  python web_browser/make_reference.py --model export_v5c_int8     # then serve.py --model export_v5c_int8
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("USE_TF", "0")

from tokenizers import Tokenizer  # noqa: E402

from common import EVAL_COMMANDS, EVAL_FAMILIES, EVAL_HELDOUT, TEST_COMMANDS, read_list  # noqa: E402
from eval_laya import load_rows  # noqa: E402
from runtime import EXPORT_DIR, CarAssistant  # noqa: E402

ODD = ["  double  space", " leading space", "trailing space ", "", " ", "เปิด  แอร์", "tab\tseparated",
       "two\nlines", "emoji 😀 test", "café naïve Ünïcödé", "ต่อWiFiหน่อย", "1,000.5 kW 25°C", "!!!???",
       "ALL CAPS COMMAND", "MiXeD CaSe", "๑๒๓ เลขไทย", "a", "▁", "<0x41>", "​zero width"]


def one_pass(folder):
    from onepass import Runner
    run = Runner(folder)
    if run.margin is None:
        raise SystemExit("[!] no ask_again_margin in laya_onepass.json: run onepass.py gate on the export first")
    tok = Tokenizer.from_file(os.path.join(folder, "tokenizer", "tokenizer.json"))
    rows = [r for p in sorted(glob.glob(os.path.join(ROOT, "eval_*.tsv"))) for r in load_rows(p)]
    texts = dict.fromkeys([r["text"] for r in rows] + read_list(TEST_COMMANDS) + ODD)
    decisions = []
    for r in rows:
        p, d = run.probs(r["text"]), run.command(r["text"])
        top = sorted(((c.replace("|", " = "), float(v)) for c, v in zip(run.classes, p)), key=lambda x: -x[1])[:3]
        decisions.append({"text": r["text"], "action": d["action"], "ask_again": d["ask_again"], "control_top": top,
                          "expected": {r["control"]: r["payload"]}})
    return {"tokens": {t: tok.encode(t, add_special_tokens=False).ids for t in texts}, "sequences": [],
            "decisions": decisions}


def questions():
    car = CarAssistant(os.path.join(EXPORT_DIR, "laya.onnx"))
    tok = Tokenizer.from_file(os.path.join(EXPORT_DIR, "tokenizer", "tokenizer.json"))
    rows = load_rows(EVAL_COMMANDS) + load_rows(EVAL_HELDOUT) + [r for p in EVAL_FAMILIES for r in load_rows(p)]
    texts = [r["text"] for r in rows] + read_list(TEST_COMMANDS) + ODD

    qs = {"control": car.qcfg["control"], **car.Q.payload_qs}
    for q in qs.values():
        texts.append(f"{q['type']} question: {q['instructions']}")
        texts += [" " + (k if not v else f"{k}: {v}") for k, v in q["criteria"].items()]
    tokens = {t: tok.encode(t, add_special_tokens=False).ids for t in dict.fromkeys(texts)}

    from laya.common import build_sequence
    from laya.train import to_internal
    max_len, head_max_len = car.agent.cfg.get("max_len", 1024), car.agent.cfg.get("head_max_len", 256)
    sequences = []
    for r in rows[:12] + rows[-12:]:
        for qid, q in qs.items():
            ids, markers = build_sequence(car.agent.tok, r["text"], to_internal(qid, q),
                                          max_len=max_len, head_max_len=head_max_len)
            sequences.append({"text": r["text"], "qid": qid, "ids": ids, "markers": markers})

    decisions = []
    for r in rows:
        d = car.decide(r["text"])
        decisions.append({k: d[k] for k in ("text", "action", "control", "payload", "control_confidence",
                                            "control_margin", "payload_confidence", "payload_margin", "ask_again")}
                         | {"control_top": d["control_top"], "payload_top": d["payload_top"],
                            "expected": {r["control"]: r["payload"]}})

    return {"tokens": tokens, "sequences": sequences, "decisions": decisions}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=EXPORT_DIR, help="export folder (default: export)")
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.model, "laya_onepass.onnx")):
        ref = one_pass(args.model)
    elif os.path.abspath(args.model) == os.path.abspath(EXPORT_DIR):
        ref = questions()
    else:
        ap.error("--model takes a one-pass export; without it the question-based export/ is used")
    out = os.path.join(HERE, "reference.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False)
    print(f"[+] {os.path.relpath(out, ROOT)}: {len(ref['tokens'])} token cases, {len(ref['sequences'])} sequences, "
          f"{len(ref['decisions'])} decisions ({os.path.getsize(out) / 2**10:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
