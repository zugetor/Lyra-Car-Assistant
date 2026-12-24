#!/usr/bin/env python3
"""
onepass.py  --  Lyra in one pass: read only the driver's words, once, and answer control and payload together

The question-based model (step2_finetune.py) reads the control question with all its options, then a payload
question: about 46 + 21 tokens for a command that is about 8 tokens long. Here the same encoder, cut to its first
layers, reads the command alone. Its token vectors are averaged and one linear layer picks one of the
(control, payload) answers found in the training data, e.g. "windows_all|OPEN". "climate/temperature|#" and
"climate/fan_mode|#" mean "a number was said": the number itself is read by rule, as before.

What it gives up: a new control needs training, where the question-based model can be asked a new question.

  train    data/train.jsonl + steps + off-topic sentences (train_offtopic.py), on the encoder of a question-based
           checkpoint -> laya_finetuned_v5c_s<seed>/
  export   laya_onepass.onnx + .data (8-bit weights, int8 math) + laya_onepass.json + tokenizer/
  gate     fit the ask-again margin on dev_commands.tsv with the exported model (written into laya_onepass.json)
  score    right answers and the ask-again gate per test set, for a checkpoint or an exported folder
  baseline the same table for a question-based export, to compare

Usage:
  python onepass.py train --seed 1                       # 11 layers, 5 epochs, a few minutes on an Apple M5 GPU
  python onepass.py export laya_finetuned_v5c_s1 --out export_v5c_int8
  python onepass.py gate export_v5c_int8 --max-asks 5
  python onepass.py score export_v5c_int8 eval_commands.tsv eval_heldout.tsv
"""
import argparse
import json
import os
import random
import shutil
import sys
import time

os.environ.setdefault("USE_TF", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from common import EVAL_COMMANDS, EVAL_FAMILIES, EVAL_HELDOUT, HERE  # noqa: E402
from eval_laya import NUMERIC, load_rows, read_number  # noqa: E402

BASE = os.path.join(HERE, "laya_finetuned_v4b")
DEV = os.path.join(HERE, "dev_commands.tsv")
DEV_STEPS = os.path.join(HERE, "dev_steps.tsv")
DEV_NUMBERS = os.path.join(HERE, "dev_numbers.tsv")        # "make it 22", "fan 3"
DEV_OFFTOPIC = os.path.join(HERE, "dev_gowajee.tsv")      # 600 sentences that aren't commands
EVALS = [EVAL_COMMANDS, EVAL_HELDOUT, *EVAL_FAMILIES]
NUMBER = "#"
STEPS = {"climate/temperature": (1, 10)}      # numbers in this range are a step up or down, not a setting
STEP_PHRASES = {   # train.jsonl has no "raise it 2 degrees"; without these the direction is a guess
    ("th", "warmer"): (["เพิ่มอุณหภูมิ", "เพิ่มแอร์", "เพิ่ม", "ขึ้นแอร์", "ขึ้นอุณหภูมิ", "ปรับแอร์ขึ้น", "ปรับอุณหภูมิขึ้น", "เพิ่มอุณหภูมิแอร์",
                       "อุ่นขึ้น", "หนาว เพิ่ม", "เย็นไป เพิ่มแอร์"], ["{n} องศา", "อีก {n} องศา", "สัก {n} องศา", "ขึ้นไป {n} องศา"]),
    ("th", "cooler"): (["ลดอุณหภูมิ", "ลดแอร์", "ลด", "ลดแอร์ลง", "ลดอุณหภูมิลง", "ปรับแอร์ลง", "ปรับอุณหภูมิลง", "ลดอุณหภูมิแอร์",
                       "เย็นลง", "ร้อน ลด", "ร้อนไป ลดแอร์"], ["{n} องศา", "อีก {n} องศา", "สัก {n} องศา", "ลงไป {n} องศา"]),
    ("en", "warmer"): (["raise the temperature", "turn the temperature up", "turn it up", "increase the temperature", "turn the AC up",
                        "bump it up", "raise it", "heat it up", "make it warmer"], ["by {n} degrees", "{n} degrees", "by {n}"]),
    ("en", "cooler"): (["lower the temperature", "turn the temperature down", "turn it down", "decrease the temperature", "turn the AC down",
                        "drop it", "lower it", "cool it down", "make it cooler"], ["by {n} degrees", "{n} degrees", "by {n}"]),
}
SEAT_PHRASES = {   # in train.jsonl every "on" names a level and only "off" doesn't, so "turn on the seat fan" came out as off.
    # Without a level it means low, by choice. {v} and {s} are train_phrases.SEAT_VENT's words.
    ("th", "low"): ["เปิด{v}{s}", "เปิด{v}ที่{s}", "เปิด{v}ของ{s}", "{v}{s}", "ขอ{v}{s}", "{s}เปิด{v}", "เบา{v}{s}", "ลด{v}{s}"],
    ("th", "high"): ["เพิ่ม{v}{s}", "เร่ง{v}{s}", "{v}{s}แรงขึ้น"],
    ("en", "low"): ["turn on the {s} {v}", "turn the {s} {v} on", "switch on the {s} {v}", "{s} {v}", "{s} {v} on", "start the {s} {v}",
                    "turn down the {s} {v}"],
    ("en", "high"): ["turn up the {s} {v}", "more {s} {v}", "boost the {s} {v}"],
    # the other side: talk of the seat fan without "ปิด" or "off" in it, now that such talk mostly means low
    ("th", "off"): ["ไม่ต้อง{v}{s}แล้ว", "เลิก{v}{s}", "{s}ไม่ต้อง{v}แล้ว", "พอแล้ว{v}{s}"],
    ("en", "off"): ["no more {s} {v}", "the {s} {v} isn't needed anymore", "I don't need the {s} {v} now", "cut the {s} {v}"],
}
SEAT_WORDS = {"th": ["ลม", "ลมเย็น", "พัดลม", "ระบายอากาศ"], "en": ["fan", "ventilation", "cooling"]}      # said more often than the rest
SEAT_UNNAMED = [("เปิดพัดลมเบาะ", "low"), ("เปิดลมเบาะ", "low"), ("เปิดเบาะเย็น", "low"), ("เปิดระบายอากาศเบาะ", "low"), ("พัดลมเบาะ", "low"),
                ("ปิดพัดลมเบาะ", "off"), ("ปิดลมเบาะ", "off"), ("ปิดเบาะเย็น", "off"), ("ปิดระบายอากาศเบาะ", "off"), ("ไม่เอาพัดลมเบาะแล้ว", "off"),
                ("turn on the seat fan", "low"), ("turn on the seat cooling", "low"), ("seat ventilation on", "low"), ("cool my seat", "low"),
                ("turn off the seat fan", "off"), ("turn off the seat cooling", "off"), ("seat ventilation off", "off"),
                ("stop cooling my seat", "off")]      # no seat named: the driver's, who is the one talking
MARGINS = [round(0.05 * i, 2) for i in range(1, 19)]


def label(control, payload):
    return f"{control}|{NUMBER if str(payload).isdigit() else payload}"


# --------------------------------------------------------------------------- the decision
def decide(probs, classes, text, margin):
    """One row of probabilities -> (control, payload, lead, ask again).

    The lead is the chosen answer's probability minus the best other answer's. With a number read by rule the chosen
    answer is the control as a whole, so its classes count together. "A number was said" without a number in the text
    falls back to the best word payload, and its lead is then 0: always ask again. 1-10 degrees is a step, not a
    setting ("raise it 2 degrees"): the answer is then the direction, warmer or cooler."""
    best = int(np.argmax(probs))
    control, payload = classes[best].split("|")
    chosen, ignored = [best], []
    if control in NUMERIC:
        n = read_number(text, control)
        same = [i for i, c in enumerate(classes) if c.startswith(control + "|")]
        step = control in STEPS and n is not None and STEPS[control][0] <= n <= STEPS[control][1]
        if n is not None and not step:
            payload, chosen = n, same
        elif step or payload == NUMBER:
            chosen = [max((i for i in same if not classes[i].endswith("|" + NUMBER)), key=lambda i: probs[i])]
            payload = classes[chosen[0]].split("|")[1]
            if step:      # the number is a step, so "a number was said" doesn't compete with the direction
                ignored = [i for i in same if classes[i].endswith("|" + NUMBER)]
    rest = max(p for i, p in enumerate(probs) if i not in chosen and i not in ignored)
    lead = max(0.0, float(sum(probs[i] for i in chosen) - rest))
    return control, None if payload == "-" else payload, lead, lead < margin


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


# --------------------------------------------------------------------------- the model
class OnePass(nn.Module):
    def __init__(self, config, n_classes):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_config(config)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return self.out(self.drop((h * m).sum(1) / m.sum(1)))


def encoder_config(folder, layers=None):
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(os.path.join(folder, "encoder"))
    if layers:
        c.num_hidden_layers = layers
        if getattr(c, "layer_types", None):
            c.layer_types = c.layer_types[:layers]
    return c


def tokenizer(folder):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(os.path.join(folder, "tokenizer"))


def load_torch(folder):
    from safetensors.torch import load_file
    with open(os.path.join(folder, "onepass.json"), encoding="utf-8") as f:
        meta = json.load(f)
    net = OnePass(encoder_config(folder), len(meta["classes"]))
    net.load_state_dict(load_file(os.path.join(folder, "model.safetensors")))
    return net.eval(), tokenizer(folder), meta


class Runner:
    """text -> probabilities, from a checkpoint folder (torch) or an exported folder (ONNX Runtime)."""

    def __init__(self, folder, threads=4):
        onnx_path = os.path.join(folder, "laya_onepass.onnx")
        self.threads = threads
        self.sess = None
        if os.path.exists(onnx_path):
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
            self.tok = tokenizer(folder)
            with open(os.path.join(folder, "laya_onepass.json"), encoding="utf-8") as f:
                self.meta = json.load(f)
        else:
            self.net, self.tok, self.meta = load_torch(folder)
        self.classes, self.margin = self.meta["classes"], self.meta.get("ask_again_margin")

    def logits(self, text):
        ids = np.array([self.tok(text.strip())["input_ids"]], np.int64)
        if self.sess:
            return self.sess.run(["logits"], {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
        with torch.no_grad():
            t = torch.from_numpy(ids)
            return self.net(t, torch.ones_like(t))[0].numpy()

    def probs(self, text):
        return softmax(self.logits(text).astype(np.float64))

    def command(self, text):
        """{"action": {control: payload} or None when it isn't a command, "ask_again": too close to call, "lead": ...}"""
        control, payload, lead, ask = decide(self.probs(text), self.classes, text, self.margin or 0.0)
        return {"action": None if control == "none" else {control: payload}, "ask_again": ask, "lead": round(lead, 4)}


# --------------------------------------------------------------------------- scoring
def right(row, control, payload):
    return control == row["control"] and (row["payload"] == "-" or str(payload) == row["payload"])


def answers(run, path):
    """[(row, control, payload, lead, right)] for one test file"""
    out = []
    for r in load_rows(path):
        c, p, lead, _ = decide(run.probs(r["text"]), run.classes, r["text"], 0)
        out.append((r, c, p, lead, right(r, c, p)))
    return out


def gate_counts(rows, margin):
    asks_right = sum(ok and lead < margin for *_, lead, ok in rows)
    acts_wrong = sum(not ok and lead >= margin for *_, lead, ok in rows)
    return asks_right, acts_wrong


def cmd_score(a):
    run = Runner(a.folder)
    margin = run.margin if a.margin is None else a.margin
    files, ms = a.files or [*EVALS, DEV, DEV_STEPS, DEV_NUMBERS, DEV_OFFTOPIC], []
    for path in files:
        rows = answers(run, path)
        asks, acts = gate_counts(rows, margin or 0)
        print(f"{os.path.basename(path):24} {sum(x[-1] for x in rows):3}/{len(rows):3} right"
              + (f", asks again on {asks} right ones, acts on {acts} wrong ones (margin {margin})" if margin else ""))
        for r, c, p, lead, ok in rows:
            if not ok and not a.quiet:
                print(f"     {r['text']}  want {r['control']}={r['payload']}  got {c}={p}  lead {lead:.2f}")
        for r, *_ in rows:                      # best of 5, tokenizing included
            took = []
            for _ in range(5):
                t0 = time.perf_counter()
                run.probs(r["text"])
                took.append(time.perf_counter() - t0)
            ms.append(1000 * min(took))
    if run.sess:
        print(f"median {np.median(ms):.1f} ms per command ({run.threads} threads)")


def cmd_baseline(a):
    """The question-based export on the same files, with the same rule for steps (its payload question gives the
    direction) and its own margin gate (common.ASK_AGAIN_MARGIN)."""
    from runtime import CarAssistant
    car, ms = CarAssistant(os.path.join(a.folder, "laya.onnx")), []
    for path in a.files or [*EVALS, DEV, DEV_STEPS]:
        n_right = asks = acts = 0
        rows = load_rows(path)
        for row in rows:
            runs = [car.decide(row["text"]) for _ in range(3)]
            ms.append(min(d["ms"]["total"] for d in runs))
            d = runs[0]
            control, payload, ask = d["control"], d["payload"], d["ask_again"]
            if control in STEPS and isinstance(payload, int) and STEPS[control][0] <= payload <= STEPS[control][1]:
                qid = car.Q.payload_of[control]
                q = car._ask(row["text"], qid, car.Q.payload_qs[qid])
                payload, ask = q["choice"], ask or q["low"]
            ok = right(row, control, payload)
            n_right, asks, acts = n_right + ok, asks + (ok and ask), acts + (not ok and not ask)
        print(f"{os.path.basename(path):24} {n_right:3}/{len(rows):3} right, asks again on {asks} right ones, "
              f"acts on {acts} wrong ones (margin {car.margin})")
    print(f"median {np.median(ms):.1f} ms per command")


def cmd_gate(a):
    """The largest margin that asks again on at most --max-asks right dev commands."""
    run = Runner(a.folder)
    rows, off = answers(run, DEV), answers(run, DEV_OFFTOPIC)
    best = MARGINS[0]
    for m in MARGINS:
        asks, acts = gate_counts(rows, m)
        print(f"margin {m:.2f}: asks again on {asks} right, acts on {acts} wrong; of {len(off)} off-topic sentences "
              f"acts on {gate_counts(off, m)[1]}")
        if asks <= a.max_asks:
            best = m
    p = os.path.join(a.folder, "laya_onepass.json" if run.sess else "onepass.json")
    with open(p, encoding="utf-8") as f:
        meta = json.load(f)
    meta["ask_again_margin"] = best
    with open(p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[+] ask_again_margin {best} -> {os.path.relpath(p)}")


# --------------------------------------------------------------------------- training
def step_commands(per_pool=60):
    """[(text, class)] for steps of the temperature: 60 per language and direction, none of them a test sentence."""
    from gen_train_data import norm, variants
    import glob
    tests = {norm(r["text"]) for p in glob.glob(os.path.join(HERE, "*_*.tsv")) for r in load_rows(p)}
    rng, out = random.Random(0), []
    for (lang, direction), (starts, ends) in STEP_PHRASES.items():
        plain = [(s, e) for s in starts for e in ends]
        rng.shuffle(plain)
        rows = []
        while len(rows) < per_pool:
            for s, e in plain:
                text = rng.choice(sorted(variants(lang, f"{s} {e}".format(n=rng.choice((1, 2, 2, 3, 3, 4, 5))))))
                if norm(text) not in tests and text not in rows and len(rows) < per_pool:
                    rows.append(text)
        out += [(t, f"climate/temperature|{direction}") for t in rows]
    return out


def seat_commands(per_pool=20, forms=2):
    """[(text, class)] for seat ventilation without a level: per seat, language and direction `per_pool` sentences (high a
    quarter of that, off half), and SEAT_UNNAMED `forms` times each. Twice as many cost 5 of 148 other dev commands. None is a test sentence or contains one. The other way round is
    fine: "turn on the driver seat fan" is how "turn on the driver seat fan to high" starts, and they differ in the answer."""
    from gen_train_data import norm, variants
    from train_offtopic import test_sentences
    from train_phrases import SEAT_VENT
    tests = test_sentences()
    held = [t for t in tests if len(t) >= 8]
    rng, out, seen = random.Random(0), [], set()

    def take(pool, lang, name, n):
        rng.shuffle(pool)
        got = 0
        for _ in range(20):
            for base in pool:
                text = rng.choice(sorted(variants(lang, base)))
                k = norm(text)
                if got < n and k not in seen and k not in tests and not any(t in k for t in held):
                    seen.add(k)
                    out.append((text, name))
                    got += 1

    for control, seats in SEAT_VENT["seats"].items():
        for (lang, level), shapes in SEAT_PHRASES.items():
            words = SEAT_WORDS[lang] + SEAT_VENT["vent"][lang]
            pool = [p.format(v=v, s=s) for p in shapes for v in words for s in seats[lang]]
            take(pool, lang, f"{control}|{level}", {"low": per_pool, "off": per_pool // 2, "high": per_pool // 4}[level])
    for base, level in SEAT_UNNAMED:
        take([base], "en" if base.isascii() else "th", f"seat_vent_driver|{level}", forms)
    return out


def cmd_train(a):
    from safetensors.torch import load_file, save_file

    from train_offtopic import casual_commands, offtopic_commands
    out = a.out or os.path.join(HERE, f"laya_finetuned_v5c_s{a.seed}")
    device = a.device if a.device != "auto" else (
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    with open(a.data, encoding="utf-8") as f:
        train = [json.loads(line) for line in f]
    names = [label(r["meta"]["control"], r["meta"]["payload"]) for r in train]
    classes = sorted(set(names))
    steps_added = [] if a.no_steps else step_commands()
    pairs = [(r["state"], classes.index(n)) for r, n in zip(train, names)] + [(t, classes.index(n)) for t, n in steps_added]
    offtopic = [] if a.no_offtopic else offtopic_commands(a.offtopic_numbers, a.offtopic_plain)
    casual = [] if a.no_offtopic else casual_commands()
    seat = [] if a.no_seat else seat_commands()
    pairs += [(t, classes.index("none|-")) for t in offtopic] + [(t, classes.index(n)) for t, n in casual + seat]

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    tok = tokenizer(a.base)
    net = OnePass(encoder_config(a.base, a.layers), len(classes))
    state = {k[len("encoder."):]: v.float() for k, v in load_file(os.path.join(a.base, "model.safetensors")).items()
             if k.startswith("encoder.")}
    missing = net.encoder.load_state_dict(state, strict=False).missing_keys    # the dropped layers are left over
    if missing:
        raise SystemExit(f"[!] {a.base} lacks {missing[:4]}")
    net.to(device)
    net.encoder.embeddings.requires_grad_(False)
    body = [p for k, p in net.encoder.named_parameters() if "embeddings" not in k]
    opt = torch.optim.AdamW([{"params": body, "lr": 3e-5}, {"params": net.out.parameters(), "lr": 1e-3}], weight_decay=0.01)
    base_lr = [g["lr"] for g in opt.param_groups]
    B, steps, step, t0 = a.batch, a.epochs * (len(pairs) // a.batch), 0, time.time()
    print(f"[*] {len(pairs)} commands, {len(classes)} answers, {a.layers} layers, {steps} steps on {device}, seed {a.seed}", flush=True)
    for epoch in range(a.epochs):
        net.train()
        order = pairs[:]
        random.shuffle(order)
        seen = []
        for i in range(0, len(order) - B + 1, B):
            b = order[i:i + B]
            enc = tok([t for t, _ in b], padding=True, return_tensors="pt")
            scale = min((step + 1) / 60, max(0.02, 1 - step / steps))
            for g, lr in zip(opt.param_groups, base_lr):
                g["lr"] = lr * scale
            loss = F.cross_entropy(net(enc["input_ids"].to(device), enc["attention_mask"].to(device)),
                                   torch.tensor([y for _, y in b], device=device), label_smoothing=a.label_smoothing)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 20 == 0:
                seen.append(loss.item())
        print(f"    epoch {epoch + 1}: loss {np.mean(seen):.3f}  ({time.time() - t0:.0f} s)", flush=True)

    os.makedirs(out, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, os.path.join(out, "model.safetensors"))
    net.encoder.config.save_pretrained(os.path.join(out, "encoder"))
    shutil.copytree(os.path.join(a.base, "tokenizer"), os.path.join(out, "tokenizer"), dirs_exist_ok=True)
    meta = {"classes": classes, "layers": a.layers, "seed": a.seed, "epochs": a.epochs, "batch": B,
            "label_smoothing": a.label_smoothing, "base": os.path.relpath(a.base, HERE),
            "data": os.path.relpath(a.data, HERE), "step_sentences": len(steps_added),
            "offtopic_sentences": len(offtopic), "casual_commands": len(casual), "seat_sentences": len(seat),
            "train_minutes": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(out, "onepass.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[+] {os.path.relpath(out)} in {meta['train_minutes']} min", flush=True)
    a.folder, a.files, a.margin, a.quiet = out, [], None, True
    cmd_score(a)


# --------------------------------------------------------------------------- export
def strip_notes(m):
    """Drop the exporter's notes from the graph: a stack trace with this computer's paths on every node."""
    del m.metadata_props[:]
    for g in [m.graph, *m.functions]:
        del g.metadata_props[:]
        for x in [*g.node, *g.value_info, *getattr(g, "initializer", []), *([*g.input, *g.output] if g is m.graph else [])]:
            del x.metadata_props[:]
            x.doc_string = ""


def cmd_export(a):
    import logging

    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    net, tok, meta = load_torch(a.folder)
    net.encoder.config._attn_implementation = "eager"
    os.makedirs(a.out, exist_ok=True)
    work = os.path.join(a.out, "tmp")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    fp32, nbits = os.path.join(work, "fp32.onnx"), os.path.join(work, "nbits.onnx")
    final = os.path.join(a.out, "laya_onepass.onnx")
    enc = tok(["เปิดแอร์ให้หน่อยครับ"], return_tensors="pt")
    seq = torch.export.Dim("seq", min=3, max=256)
    torch.onnx.export(net, (enc["input_ids"], enc["attention_mask"]), fp32, dynamo=True,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_shapes={"input_ids": {1: seq}, "attention_mask": {1: seq}}, external_data=True, verbose=False)
    q = MatMulNBitsQuantizer(fp32, bits=a.bits, block_size=128, is_symmetric=True, accuracy_level=4,
                             op_types_to_quantize=("MatMul",))
    q.process()
    del q.model.model.graph.value_info[:]      # shapes from before the weights were packed: quantize_dynamic trips on them
    q.model.save_model_to_file(nbits, use_external_data_format=True)
    small = os.path.join(work, "small.onnx")
    quantize_dynamic(nbits, small, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["Gather"],
                     use_external_data_format=True)
    for p in (final, final + ".data"):
        if os.path.exists(p):
            os.remove(p)          # onnx appends to an existing data file
    m = onnx.load(small)
    strip_notes(m)
    onnx.save_model(m, final, save_as_external_data=True, all_tensors_to_one_file=True,
                    location="laya_onepass.onnx.data", size_threshold=1024)
    os.chmod(final + ".data", 0o644)

    texts = [r["text"] for p in (EVAL_COMMANDS, DEV) for r in load_rows(p)] + ["แอร์", "ช่วย" + "เปิดกระจกให้หน่อยครับ " * 12]
    rows = [np.array([tok(t)["input_ids"]], np.int64) for t in texts]
    with torch.no_grad():
        want = [net(torch.from_numpy(x), torch.ones(x.shape, dtype=torch.int64))[0].numpy() for x in rows]
    worst = {}
    for name, path in (("fp32", fp32), ("quantized", final)):
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        got = [s.run(["logits"], {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0] for x in rows]
        diff = max(float(np.abs(g - w).max()) for g, w in zip(got, want))
        flips = sum(int(g.argmax() != w.argmax()) for g, w in zip(got, want))
        worst[name] = (diff, flips)
        print(f"   {name} vs torch: max |logit diff| {diff:.4f}, answers that flip {flips}/{len(texts)}")
    if worst["fp32"][0] > 1e-2 or worst["fp32"][1]:
        raise SystemExit("[!] FP32 ONNX does not match torch")
    shutil.rmtree(work)
    shutil.copytree(os.path.join(a.folder, "tokenizer"), os.path.join(a.out, "tokenizer"), dirs_exist_ok=True)
    tj = os.path.join(a.out, "tokenizer", "tokenizer.json")      # compact: 7 MB instead of 17
    with open(tj, encoding="utf-8") as f:
        compact = json.load(f)
    with open(tj, "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False, separators=(",", ":"))
    mb = sum(os.path.getsize(p) for p in (final, final + ".data")) / 2**20
    report = {**{k: meta[k] for k in ("classes", "layers", "seed")}, "ask_again_margin": None, "src": os.path.relpath(a.folder, HERE),
              "bits": a.bits, "accuracy_level": 4, "onnx_mb": round(mb, 1),
              "quant_vs_torch_max_logit_diff": round(worst["quantized"][0], 4), "quant_flips": worst["quantized"][1]}
    with open(os.path.join(a.out, "laya_onepass.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[+] laya_onepass.onnx + .data ({a.bits}-bit): {mb:.1f} MB in {os.path.relpath(a.out)}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--data", default=os.path.join(HERE, "data", "train.jsonl"))
    p.add_argument("--base", default=BASE, help="question-based checkpoint whose encoder to start from")
    p.add_argument("--layers", type=int, default=11)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-steps", action="store_true", help='leave out the "raise it 2 degrees" sentences')
    p.add_argument("--no-seat", action="store_true", help="leave out the seat ventilation sentences without a level")
    p.add_argument("--no-offtopic", action="store_true", help="leave out train_offtopic.py: sentences that aren't commands, and casual ones that are")
    p.add_argument("--offtopic-numbers", type=int, default=2, help="sentences per off-topic number template")
    p.add_argument("--offtopic-plain", type=int, default=1, help="forms of each off-topic sentence without a number")
    p.add_argument("--device", default="auto")
    p.add_argument("--out")
    p.set_defaults(run=cmd_train)
    p = sub.add_parser("gate")
    p.add_argument("folder")
    p.add_argument("--max-asks", type=int, default=5, help="right dev commands it may ask again about")
    p.set_defaults(run=cmd_gate)
    p = sub.add_parser("export")
    p.add_argument("folder")
    p.add_argument("--out", default=os.path.join(HERE, "export_v5c_int8"))
    p.add_argument("--bits", type=int, default=8, choices=[4, 8])
    p.set_defaults(run=cmd_export)
    p = sub.add_parser("score")
    p.add_argument("folder")
    p.add_argument("files", nargs="*")
    p.add_argument("--margin", type=float)
    p.add_argument("--quiet", action="store_true", help="don't list the wrong answers")
    p.set_defaults(run=cmd_score)
    p = sub.add_parser("baseline")
    p.add_argument("folder", help="question-based export, e.g. export_v4b_int8")
    p.add_argument("files", nargs="*")
    p.set_defaults(run=cmd_baseline)
    a = ap.parse_args()
    a.run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
