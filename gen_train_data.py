#!/usr/bin/env python3
"""
gen_train_data.py  --  build Laya fine-tuning data from train_phrases.py

For every control and payload it expands the phrase bank (each object word x each verb template,
politeness prefixes / suffixes, number values, Thai spacing and English casing variants), dedupes,
and samples up to a cap per (control, payload, language) so no class drowns the others.

Each row asks what the car runtime asks: the control question from car_questions.json, plus the
payload question of that control (none for numbers, which are read by rule, and for `none`):

  {"state": "เปิดฝาท้ายหน่อย", "questions": {"control": {...}, "p_motion": {...}},
   "expected": {"control": "tailgate", "p_motion": "OPEN"}, "meta": {...}}

Leak check: no generated sentence may equal (after lower-casing and dropping spaces / punctuation)
a sentence in eval_commands.tsv or eval_heldout.tsv. Those are dropped and counted. Sentences that
contain an eval sentence (or the reverse) are counted too, so you can see how close training is.
The phrase-family test sets (EVAL_FAMILIES in common.py: up/down, A/C mode, seat levels, music) are
kept out harder: when any wrapped form of a phrase ("ช่วย…หน่อย", "please …") equals a test sentence,
every form of that phrase is dropped, and "the" / "my" in front doesn't count ("the trunk up" goes
when "trunk up" is a test sentence). The dropped phrases are listed.

Pools are sampled per (control, payload, language, family): the plain phrasings, and on their own the
up/down phrasings, single windows, song names and music requests the car can't do, so the new
patterns always get their share. Within a pool every template, then every phrase, gets a turn before
any gets a second wrapped form (balanced()), so each phrasing in the bank makes it into training. Then a filler word ("ก็", "แล้วก็", "um") goes in front of a share of
every class (--filler), so it never decides the answer.

Writes data/train.jsonl (generated) and data/val.jsonl (eval_commands.tsv in the same format).
--questions picks another question file; the sentences stay the same, only the question text in each row changes.

Usage:
  python gen_train_data.py
  python gen_train_data.py --cap 60 --seed 7
  python gen_train_data.py --questions questions/v4_short.json --out data_v4
"""
import argparse
import json
import os
import random
import re
from collections import Counter

import train_phrases as P
from common import CAR_QUESTIONS, EVAL_COMMANDS, EVAL_FAMILIES, EVAL_HELDOUT, HERE

DATA_DIR = os.path.join(HERE, "data")
TH_VERBS = ("เปิด", "ปิด", "ลด", "ขึ้น", "ยก", "หยุด", "เลื่อน", "แง้ม", "ดึง", "กาง", "เก็บ", "ตั้ง", "ปรับ", "เพิ่ม",
            "เร่ง", "เล่น", "ข้าม", "เปลี่ยน", "ย้อน", "กลับ", "เบา", "ใช้", "เข้า", "ไป", "เชื่อม", "สตาร์ท", "ทำ", "เอา",
            "ดัน", "กด", "ถอย")
EN_VERBS = ("open", "close", "shut", "roll", "lower", "raise", "put", "stop", "hold", "freeze", "pop", "lift", "slide",
            "tilt", "pull", "retract", "draw", "turn", "start", "switch", "set", "kill", "make", "change", "adjust",
            "increase", "decrease", "speed", "slow", "enable", "disable", "activate", "deactivate", "play", "resume",
            "pause", "skip", "go", "replay", "mute", "launch", "connect", "show", "warm", "cool", "blow", "continue",
            "unpause", "silence", "bring", "drop", "let", "wind", "swing", "push", "vent", "roll", "get", "add", "save",
            "like", "remove", "download", "share", "make")


# --------------------------------------------------------------------------- variants
def th_variants(base):
    out = set()
    verb = next((v for v in TH_VERBS if base.startswith(v)), None)
    prefixes = P.TH_PREFIX if verb else [""]
    for pre in prefixes:
        for suf in P.TH_SUFFIX:
            if "หน่อย" in suf and base.endswith("หน่อย"):    # no "ดังขึ้นหน่อยหน่อย"
                continue
            out.add(f"{pre}{base}{suf}")
    if verb and not base[len(verb):].startswith(" "):            # ASR sometimes puts a space after the verb
        out.add(f"{verb} {base[len(verb):]}")
    return out


def en_variants(base):
    out = set()
    is_verb = base.split()[0].lower().strip(",") in EN_VERBS
    for pre in (P.EN_PREFIX if is_verb else [""]):
        for suf in P.EN_SUFFIX:
            if "please" in pre and "please" in suf:
                continue
            t = f"{pre}{base}{suf}"
            out.add(t)
            out.add(t[0].upper() + t[1:])
    return out


def variants(lang, base):
    return th_variants(base) if lang == "th" else en_variants(base)


def fill(templates, **slots):
    """Expand templates over every combination of slot values."""
    out = []
    for t in templates:
        combos = [{}]
        for k, vals in slots.items():
            if "{" + k + "}" in t:
                combos = [dict(c, **{k: v}) for c in combos for v in vals]
        out += [t.format(**c) for c in combos]
    return out


def made_up_names(lang):
    """MADE_UP_NAMES: names of 2-4 syllables, some with a space inside, from a fixed seed."""
    spec, rng, out = P.MADE_UP_NAMES[lang], random.Random(f"names-{lang}"), []
    while len(out) < spec["count"]:
        parts = [rng.choice(spec["syllables"]) for _ in range(rng.randint(2, 4))]
        cut = rng.randint(1, len(parts) - 1) if len(parts) > 2 and rng.random() < 0.5 else len(parts)
        name = "".join(parts[:cut]) + (" " + "".join(parts[cut:]) if cut < len(parts) else "")
        if lang == "en":
            name = " ".join(w.capitalize() for w in name.split())
        if name not in out:
            out.append(name)
    return out


# --------------------------------------------------------------------------- phrase bank -> (text, control, payload, lang)
def expand(strict_keys=frozenset()):
    """pools: (control, payload, lang, family) -> {template: {phrase: set(wrapped forms)}}. A phrase any of whose
    forms is a family test sentence (strict_keys) is dropped with all its forms; returns (pools, dropped phrases)."""
    pools, dropped = {}, []

    def add(control, payload, lang, templates, family="", **slots):
        pool = pools.setdefault((control, payload, lang, family), {})
        for t in templates:
            for b in fill([t], **slots):
                vs = variants(lang, b)
                if any(strict_key(v) in strict_keys for v in vs):
                    dropped.append(b)
                    continue
                pool.setdefault(t, {}).setdefault(b, set()).update(vs)

    for control, spec in P.MOTION.items():
        for lang in ("th", "en"):
            for payload, tmpl in spec[lang].items():
                add(control, payload, lang, tmpl, o=spec[f"{lang}_obj"])
            for payload, tmpl in spec.get(f"{lang}_updown", {}).items():
                add(control, payload, lang, tmpl, "updown", o=spec[f"{lang}_obj"])
            if f"{lang}_one" in spec:
                for payload in spec[lang]:
                    tmpl = spec[lang][payload] + spec.get(f"{lang}_updown", {}).get(payload, [])
                    add(control, payload, lang, tmpl, "one", o=spec[f"{lang}_one"])
    for lang in ("th", "en"):
        for payload, bases in P.AIRCON[lang].items():
            add("climate/mode", payload, lang, bases)
        for n in P.TEMP_NUMBER["numbers"]:
            add("climate/temperature", str(n), lang, P.TEMP_NUMBER[lang], n=[n])
        for payload, bases in P.TEMP_DIR[lang].items():
            add("climate/temperature", payload, lang, bases)
        for n in P.FAN_NUMBER["numbers"]:
            add("climate/fan_mode", str(n), lang, P.FAN_NUMBER[lang], n=[n])
        for payload, bases in P.FAN_DIR[lang].items():
            add("climate/fan_mode", payload, lang, bases)
        sv = P.SEAT_VENT
        for control, seats in sv["seats"].items():
            for level, words in sv["levels"][lang].items():
                add(control, level, lang, sv[lang]["on"], v=sv["vent"][lang], s=seats[lang], l=words)
            add(control, "off", lang, sv[lang]["off"], v=sv["vent"][lang], s=seats[lang])
        for control, spec in P.SWITCH.items():
            for payload, tmpl in P.SWITCH_VERBS[lang].items():
                add(control, payload, lang, tmpl, o=spec[f"{lang}_obj"])
        for payload, bases in P.MEDIA[lang].items():
            add("media", payload, lang, bases)
        names = P.MEDIA_NAMES[lang]["names"] + made_up_names(lang)
        add("media", "play", lang, P.MEDIA_NAMES[lang]["templates"], "names", x=names)
        for payload, bases in P.APPS[lang].items():
            add("open_app", payload, lang, bases)
        add("none", "-", lang, P.NONE[lang])
        add("none", "-", lang, P.MEDIA_NONE[lang], "media")
    return pools, dropped


def round_robin(lists):
    out, i = [], 0
    while any(i < len(x) for x in lists):
        out += [x[i] for x in lists if i < len(x)]
        i += 1
    return out


def balanced(rng, pool, keep):
    """One pool's sentences in the order they are taken: a turn for every template, within a template a turn for
    every phrase (object word, number), a random wrapped form each time. So every hand-written phrasing gets in
    before any gets a second form, and verb phrases (6 prefixes x 12 suffixes) don't crowd out the others."""
    streams = []
    for t in sorted(pool):
        bases = sorted(pool[t])
        rng.shuffle(bases)
        forms = []
        for b in bases:
            f = sorted(v for v in pool[t][b] if keep(v))
            rng.shuffle(f)
            forms.append(f)
        streams.append(round_robin(forms))
    rng.shuffle(streams)
    return list(dict.fromkeys(round_robin(streams)))


# --------------------------------------------------------------------------- rows
def norm(t):
    return re.sub(r"[\s.,!?'\"’\-]", "", t.lower())


def strict_key(t):
    """norm() without a leading "the" / "my", for the family test sets."""
    return norm(re.sub(r"^(?:the|my)\s+", "", t.strip().lower()))


def load_eval(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            t, c, p = line.rstrip("\n").split("\t")
            rows.append((t, c, p))
    return rows


class RowMaker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.label_of = {v: k for k, v in cfg.get("label_to_key", {}).items()}
        self.group_of = {c: g for g, spec in cfg["payloads"].items() for c in spec["controls"]}

    def __call__(self, text, control, payload, lang):
        qs = {"control": self.cfg["control"]}
        exp = {"control": self.label_of.get(control, control)}
        g = self.group_of.get(control)
        if g and not payload.isdigit() and payload != "-":
            spec = self.cfg["payloads"][g]["question"]
            if payload in spec["criteria"]:
                qs[f"p_{g}"] = spec
                exp[f"p_{g}"] = payload
        return {"state": text, "questions": qs, "expected": exp,
                "meta": {"control": control, "payload": payload, "lang": lang}}


def with_filler(rng, lang, t):
    f = rng.choice(P.TH_FILLER if lang == "th" else P.EN_FILLER)
    if lang == "en":
        t = t[0].lower() + t[1:] if t[1:2].islower() else t
        return (f + t) if rng.random() < 0.5 else (f + t)[0].upper() + (f + t)[1:]
    return f + t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", type=int, default=40, help="max sentences per (control, payload, language)")
    ap.add_argument("--number-cap", type=int, default=6, help="max sentences per number value and language")
    ap.add_argument("--none-cap", type=int, default=150, help="max 'none' sentences per language")
    ap.add_argument("--updown-cap", type=int, default=30, help="max up/down sentences per part, payload, language")
    ap.add_argument("--one-cap", type=int, default=20, help="max single-window sentences per payload and language")
    ap.add_argument("--names-cap", type=int, default=80, help="max 'play <name>' sentences per language")
    ap.add_argument("--media-none-cap", type=int, default=30, help="max music requests the car can't do, per language")
    ap.add_argument("--filler", type=float, default=0.15, help="share of sentences that get a filler word in front")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--questions", default=CAR_QUESTIONS, help="question file the rows ask (default car_questions.json)")
    ap.add_argument("--out", default=DATA_DIR, help="folder for train.jsonl and val.jsonl (default data/)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    cfg = json.load(open(args.questions, encoding="utf-8"))
    make = RowMaker(cfg)
    evals = load_eval(EVAL_COMMANDS) + load_eval(EVAL_HELDOUT)
    eval_norm = {norm(t) for t, _, _ in evals}
    held_norm = [norm(t) for t, _, _ in load_eval(EVAL_HELDOUT)]
    family = [t for p in EVAL_FAMILIES for t, _, _ in load_eval(p)]
    strict = frozenset(strict_key(t) for t in family)
    eval_norm |= {norm(t) for t in family}
    caps = {"updown": args.updown_cap, "one": args.one_cap, "names": args.names_cap, "media": args.media_none_cap}

    pools, dropped_phrases = expand(strict)
    rows, dropped, stats, fam_stats, fillers = [], 0, Counter(), Counter(), 0
    for (control, payload, lang, fam), pool in sorted(pools.items()):
        n_all = len({v for t in pool.values() for vs in t.values() for v in vs})
        clean = balanced(rng, pool, lambda v: norm(v) not in eval_norm)
        dropped += n_all - len(clean)
        cap = (caps[fam] if fam else args.none_cap if control == "none" else args.number_cap if payload.isdigit()
               else args.cap)
        for t in clean[:cap]:
            if rng.random() < args.filler:
                ft = with_filler(rng, lang, t)
                if norm(ft) not in eval_norm and strict_key(ft) not in strict:
                    t, fillers = ft, fillers + 1
            rows.append(make(t, control, payload, lang))
            stats[(control, lang)] += 1
            fam_stats[fam] += 1
    rng.shuffle(rows)

    near = [(r["state"], h) for r in rows for h in held_norm
            if len(h) >= 4 and (h in norm(r["state"]) or norm(r["state"]) in h)]
    fam_near = [(r["state"], t) for r in rows for t in family
                if len(norm(t)) >= 4 and norm(t) in norm(r["state"])]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "val.jsonl"), "w", encoding="utf-8") as f:
        for t, c, p in load_eval(EVAL_COMMANDS):
            lang = "th" if re.search(r"[฀-๿]", t) else "en"
            f.write(json.dumps(make(t, c, p, lang), ensure_ascii=False) + "\n")

    controls = sorted({c for c, _ in stats})
    print(f"[+] {os.path.relpath(args.out)}/train.jsonl: {len(rows):,} rows ({sum(len(r['questions']) for r in rows):,} questions)")
    print(f"    {'control':22} {'th':>5} {'en':>5}")
    for c in controls:
        print(f"    {c:22} {stats[(c, 'th')]:5} {stats[(c, 'en')]:5}")
    print("    by family: " + ", ".join(f"{k or 'plain'} {v}" for k, v in sorted(fam_stats.items()))
          + f"; {fillers} with a filler word in front")
    print(f"[+] {os.path.relpath(args.out)}/val.jsonl: {len(load_eval(EVAL_COMMANDS))} rows (eval_commands.tsv)")
    print(f"[*] leak check: dropped {dropped} generated sentences equal to an eval sentence")
    print(f"[*] family test sets ({len(family)} sentences): dropped {len(dropped_phrases)} phrases with every form: "
          + ", ".join(repr(b) for b in dropped_phrases))
    print(f"[*] {len(fam_near)} training sentences contain a family test sentence, e.g. "
          + ", ".join(f"{a!r}~{b!r}" for a, b in fam_near[:6]))
    print(f"[*] {len(near)} training sentences contain a held-out sentence or sit inside one, e.g. "
          + ", ".join(f"{a!r}~{b!r}" for a, b in near[:4]))
    print("[*] samples:")
    for r in rows[:12]:
        print(f"    {r['state']!r:50} -> {r['expected']}")


if __name__ == "__main__":
    main()
