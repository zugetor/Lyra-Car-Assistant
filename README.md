# Lyra Car Assistant

**Thai and English voice commands for a car, understood offline by a slimmed-down Laya model.**

Say "เปิดแอร์ 23 องศา", "Open the tailgate" or "เพลงถัดไป". Lyra takes the text from whatever speech recognizer you
use and turns it into a car action — a control key plus a payload: `climate/temperature = 23`, `tailgate = OPEN`,
`media = next`. No cloud call. The model runs on the device, or right in a browser tab.

```
speech -> text -> Lyra reads the command once -> 1 of 41 answers, e.g. "tailgate|OPEN" (numbers read by rule) -> car
```

Where it stands: the current model answers in **one pass** — it reads only the driver's words, once. It's 132 MB and
takes about 3 ms per command on a Mac (20–40 ms in the browser). It gets 173 of 184 new sentences right (94%), and
of 537 sentences that aren't commands at all it acts on one. The commands were all typed by one person, though, so real
recordings from real drivers are the test that counts — that and latency/RAM on the actual hardware.

The model before it was asked questions instead ("which control?", then "which payload?"). It's still here: the
one-pass model grows out of it, and most of [How it works](#how-it-works) is about it.

## Try it in your browser

**[gh.zugetor.com/Lyra-Car-Assistant](https://gh.zugetor.com/Lyra-Car-Assistant/)** — nothing to install. The
page pulls the model from [Hugging Face](https://huggingface.co/zugetor/Lyra-Car-Assistant-enth) (~140 MB with the
tokenizer, once; after that it loads from the browser's cache in under a second) and runs it in the tab.

Or run the same page against your own export:

```bash
.venv/bin/python web_browser/fetch_vendor.py                      # once — ONNX Runtime Web into web_browser/vendor/
.venv/bin/python web_browser/serve.py --model export_v5c_int8     # then open http://127.0.0.1:8081/
```

The page — *Lyra Car Assistant · Running locally in the browser* — does everything in the tab: tokenizing, running the
model, deciding. `serve.py` only hands out files; without `--model` it serves `export/`, the question-based model. Type
a command, or click one of the examples. They're split into "Unseen sentences" (`eval_heldout.tsv`) and "Familiar
sentences" (`eval_commands.tsv`, close to the training data), and each one turns green or red against its expected
answer. "Unseen" means not in the training data as written: 22 of the 52 do appear inside a longer training sentence,
see [Take these numbers with salt](#take-these-numbers-with-salt).

No model yet? Build the whole thing first (below), or download it from Hugging Face into `export_v5c_int8/`.

### Publishing

```bash
hf upload zugetor/Lyra-Car-Assistant-enth export_v5c_int8 .
```

That uploads the bundle and leaves the model card alone: the card lives only on Hugging Face, the code only here.

The demo on GitHub Pages is built by `.github/workflows/pages.yml` on every push to `master` that touches
`web_browser/` (one-time setup: Settings → Pages → Source: GitHub Actions). It runs `web_browser/build_pages.py`,
which copies the page and ONNX Runtime Web into `_site/` and writes a `config.js` pointing at the Hugging Face repo.
The model isn't part of the site. `build_pages.py` pins a Hugging Face commit (`HF_REVISION`), because the browser
caches by URL; after a new upload, put the new commit id there. To try the site the way Pages serves it:

```bash
python3 web_browser/build_pages.py && python3 -m http.server 8082 --bind 127.0.0.1 --directory _site
```

GitHub Pages can't send the COOP/COEP headers ONNX Runtime Web needs for threads, so `web_browser/coi-sw.js`, a
service worker, adds them and the page reloads once on the first visit. Hugging Face sends CORS headers, which is
all the cross-origin fetches need.

## Build it

```bash
./run.sh                      # venv -> download -> prune vocab -> check -> zero-shot eval
./run.sh --sweep              # just print vocab size / model size per --min-count
./run.sh --min-count 100      # smaller model, more rare English words split

# the question-based model with short questions: where the one-pass model starts
.venv/bin/python gen_train_data.py                      # data/train.jsonl + data/val.jsonl
.venv/bin/python gen_train_data.py --questions questions/v4_short.json --out data_v4
.venv/bin/python step2_finetune.py --data data_v4/train.jsonl --eval data_v4/val.jsonl --label-smoothing 0.2 --out laya_finetuned_v4b

# the one-pass model
.venv/bin/python onepass.py train --seed 3              # -> laya_finetuned_v5c_s3/, a few minutes on Apple MPS (M5)
.venv/bin/python onepass.py export laya_finetuned_v5c_s3 --out export_v5c_int8      # ONNX, 8-bit + tokenizer
.venv/bin/python onepass.py gate export_v5c_int8        # ask-again margin, from dev_commands.tsv
.venv/bin/python onepass.py score export_v5c_int8       # add file names to score other sets
.venv/bin/python web_browser/make_reference.py --model export_v5c_int8      # Python answers for the page's ?selftest
```

The question-based model with the full questions (`car_questions.json`), as a bundle of its own:

```bash
.venv/bin/python step2_finetune.py                      # ~70 min on Apple MPS -> laya_finetuned_enth/
.venv/bin/python eval_laya.py --models pruned finetuned # before vs after
.venv/bin/python step3_export_onnx.py                   # export/laya.onnx + laya.onnx.data (8-bit) + bundle
.venv/bin/python eval_laya.py --models finetuned onnx   # torch vs ONNX
.venv/bin/python web_test/server.py                     # http://127.0.0.1:8080 — same page, Python runs the model
```

You need ~3 GB of free disk (the venv with torch alone is ~1.1 GB) and Python 3.11+. `run.sh` uses `python3` —
override with `PYTHON=...` — and rebuilds `.venv` whenever it's missing, broken, or built with a different Python.
One catch: `onnxruntime` has no Python 3.15 wheel yet (Nov 2026), so run step 3 with 3.14.

## Use it from Python

```python
from huggingface_hub import snapshot_download
from onepass import Runner

car = Runner(snapshot_download("zugetor/Lyra-Car-Assistant-enth", local_dir="lyra-model"))
car.command("เปิดฝาท้ายหน่อย")     # {'action': {'tailgate': 'OPEN'}, 'ask_again': False, 'lead': 0.9103}
car.command("Call mom")            # {'action': None, 'ask_again': False, 'lead': 0.884}
```

## What it understands

| control | key | payloads |
| :--- | :--- | :--- |
| Climate mode | `climate/mode` | on, auto (auto mode), off |
| Climate temperature | `climate/temperature` | 17–33 (°C), or warmer / cooler when there's no number or the number is a step ("2 degrees warmer") |
| Climate fan | `climate/fan_mode` | 0–7, or up / down when no number |
| Windows | `windows_all` | OPEN, CLOSE, STOP (one window on its own counts as all of them, for now) |
| Tailgate | `tailgate` | OPEN, CLOSE, STOP |
| Sunroof | `sunroof` | OPEN, CLOSE, STOP |
| Sunshade | `sunshade` | OPEN, CLOSE, STOP |
| Driver / passenger seat ventilation | `seat_vent_driver`, `seat_vent_passenger` | off, low, high ("medium" is low: the car has two levels). On without a level is low, and without a seat it's the driver's |
| Daytime running lights | `drl` | on, off |
| Phone wireless charger | `wireless_charging` | on, off |
| Media | `media` | play, pause, next, previous, volume_up, volume_down, mute |
| Open app | `open_app` | carplay, android_auto |

Plus everyday car words — CarPlay, Android Auto, Bluetooth, Wi-Fi, battery, charging current, AC / DC charging.
Charge limit, settings, seat memory, seat heating, child lock and speed-limit warning were here once and got cut as
unused. More controls will come.

## Files

| file | what it does |
| :--- | :--- |
| `step0_download.py` | Fetches the Laya model (pinned revision, ~650 MB), wikitext-103 English text (~315 MB) and 500 Thai Wikipedia articles for testing (`--langs en,th,zh` adds Chinese). Writes `cache/manifest.json`. |
| `step1_prune_vocab.py` | Builds the English + Thai vocab (`--langs`), writes a pruned tokenizer and slices the embedding table into `laya_pruned_enth/` — same layout as the Hub repo, so `laya.load("laya_pruned_enth")` just works. |
| `check_step1.py` | Pass/fail checks on the pruned tokenizer and weights, plus RAM and size. Exit code 1 on failure. |
| `eval_laya.py` | Runs any checkpoint (`--models original pruned finetuned onnx`, default the first two) on every eval set with a question file. Accuracy, confusions, latency, both ask-again gates. Exits 1 if the pruned model answers differently on a command that tokenizes the same. |
| `train_phrases.py` | The phrase bank: object words, verb templates and whole sentences for every control and payload, in Thai and English. **New ways of saying things go here.** |
| `gen_train_data.py` | Expands the phrase bank (politeness words, numbers, spacing and casing, filler words), takes every phrasing in turn up to a cap per class, drops anything identical to an eval sentence (and every wrapped form of a phrase-family test sentence), writes `data/train.jsonl` and `data/val.jsonl`. `--questions` / `--out` write the same sentences with another question file. |
| `step2_finetune.py` | Fine-tunes `laya_pruned_enth/` with `laya.train.finetune` (4 epochs, options shuffled every epoch), calibrates, writes `laya_finetuned_enth/`. |
| `step3_export_onnx.py` | Exports the whole decision model (encoder + head) to ONNX, checks it against torch on real questions of several lengths, stores the weights in 8 bits with int8 math (`--quant weight4` for 4 bits), and writes the bundle to `export/`. |
| `runtime.py` | `CarAssistant` — the decision logic for the question-based model. `car.decide("เปิดฝาท้ายหน่อย")["action"]` → `{"tailgate": "OPEN"}`. |
| `web_browser/` | **The main page.** `onepass.js` (the one-pass model on ONNX Runtime Web), `lyra.js` (tokenizer, number rule, and the question-based runtime), `index.html`, `config.js` (where the model is), `serve.py`, `fetch_vendor.py` (pinned onnxruntime-web, SHA-256 checked), `make_reference.py`, and for GitHub Pages `build_pages.py` + `coi-sw.js`. |
| `web_test/` | *Lyra Car Assistant · Web test* — the same kind of page, but Python runs the model. `server.py` (standard library, 127.0.0.1 only) + `index.html`. |
| `car_questions.json` | The questions the question-based model is asked (v3): one `control` choice question, one payload question per payload group — the four moving parts each have their own, because up and down flip between them — and `label_to_key` (the model sees `aircon`, the car gets `climate/mode`). |
| `questions/` | `v1_controls.json` (11 controls + none), `v2_media_apps.json` (v1 + media, apps, warmer/cooler; the previous `car_questions.json`, one shared open/close question) and `v4_short.json` (the v3 questions with one- or two-word labels and nothing else: 38 tokens instead of 189 for the control question, see [Shorter questions](#shorter-questions)). |
| `eval_commands.tsv` | 89 labeled Thai / English commands ("familiar"). Used to pick the questions. |
| `eval_heldout.tsv` | 52 labeled paraphrases ("unseen"). Never used to tune anything; 22 of them do sit inside a longer training sentence. |
| `eval_updown.tsv`, `eval_aircon_mode.tsv`, `eval_seat_vent.tsv`, `eval_media.tsv` | Phrase-family test sets (59 / 28 / 17 / 43): up and down for the tailgate, windows, sunroof and shade; A/C on vs auto vs off; seat levels; music (previous track, song names, requests the car can't do, filler words). Each starts with phrases the v2 model got wrong. Kept out of the training data, polite wrappers included. |
| `onepass.py` | **The current model**, one pass: train, export, fit the ask-again margin, score, and `Runner` to use it (see [One pass](#one-pass-the-current-model)) |
| `train_offtopic.py` | Extra training sentences for the one-pass model: talk that isn't a command, and commands in casual words |
| `eval_fresh.tsv`, `eval_steps.tsv`, `eval_numbers.tsv`, `eval_seat_on.tsv` | Test sets (184 / 24 / 38 / 24) for the one-pass model: mixed new sentences, temperature steps ("2 degrees warmer"), numbers in few words ("let's go with 23"), and seat ventilation without a level |
| `eval_gowajee.tsv`, `eval_chatter.tsv` | Sentences that aren't car commands (456 / 81). The first are transcripts of the [Gowajee corpus](https://github.com/ekapolc/gowajee_corpus) v0.9.3 (dev and test speakers, music and A/C requests left out; Chulalongkorn University, MIT License, Copyright (c) 2018) |
| `dev_commands.tsv`, `dev_steps.tsv`, `dev_numbers.tsv`, `dev_seat_on.tsv`, `dev_gowajee.tsv` | Dev sets (148 / 18 / 80 / 14 / 600) for picking a run and the ask-again margin; not for reporting. `dev_gowajee.tsv` is from Gowajee's train speakers |
| `keep_text.txt` | English text whose tokens survive pruning no matter what — prompt words, control keys, commands, car words. **Add new English words here.** |
| `test_commands.txt` | Thai / English commands per control. Their tokens are kept too, and the check insists each one tokenizes exactly as before. |
| `common.py` | Shared paths, constants, script ranges, text loaders. |

## How it works

### Pruning the vocabulary

Laya has exactly one vocab-sized weight: `encoder.embeddings.tok_embeddings.weight` [256000, 768]. No MLM decoder,
and the head scores options at `<mask>` positions — so cutting the vocab means slicing that table and the tokenizer,
nothing else.

What stays: special and added tokens, the 255 byte-fallback tokens, bare `▁`. Every token containing a Thai
character. Single characters — ASCII, Latin letters (`é ü ñ`), a short symbol list (`° ℃ ’ “ ” … ×`, and the
zero-width space U+200B that Thai text uses as a word break). ASCII tokens that show up at least `--min-count` times
in wikitext-103. Every token produced by `keep_text.txt`, `test_commands.txt` and the question files — as written,
lower-cased, upper-cased, and glued to Thai with no space (`ต่อWiFi`, which tokenizes without the leading `▁`).

Then the closure: every piece a BPE merge needs to build a kept token. Skip it and words quietly fall apart into
bytes.

Everything else goes — Chinese and other CJK (unless `--langs en,th,zh`), Cyrillic, Arabic, Hangul, Devanagari,
accented Latin words, non-English ASCII, code, emoji. Nothing crashes on dropped words; byte fallback still covers
them. Which is exactly why checking for `<unk>` proves nothing. The checks compare token sequences against the
original tokenizer instead.

### Fine-tuning the question-based model

`gen_train_data.py` expands the phrase bank into 4,448 sentences, half Thai and half English (8,248 questions). Each
control gets several object words — ฝาท้าย / ประตูหลัง / ท้าย / ท้ายรถ / ประตูท้าย / ฝากระโปรงท้าย, the tailgate /
trunk / boot / rear hatch / liftgate — times several verbs, politeness words and numbers. Also warmer/cooler
phrasings, all 7 media actions, both apps, and 300 `none` sentences, some of them car controls we don't support
("เปิดไฟหน้า", "lock the doors"). The model has to learn to say "not mine".

Some families are sampled on their own so they always get their share: up and down for each moving part (480 —
ขึ้น / up opens the tailgate but closes a window), one window on its own (120), asking for a song or artist by name
(160, including made-up names, so a name the model has never seen still means play), and music requests the car
can't do (60, `none`: "เพลงนี้ชื่ออะไร", "add this to my playlist"). A filler word goes in front of 15% of all
sentences ("ก็", "แล้วก็", "um", a wake word), so it never decides the answer.

Within each class, every template and then every phrase gets a turn before any gets a second wrapped form. Drawing
at random, as v2 did, let phrases that start with a verb (72 wrapped forms each) crowd out the rest: "too loud"
never made it into training, and one run turned "Louder please" into volume down. Balanced, the run-to-run noise
dropped and every phrasing in the bank gets trained.

`step2_finetune.py` then runs `laya.train.finetune` from the pruned checkpoint: 4 epochs, 492 updates, effective
batch 64, options shuffled every epoch, 400 items held back for calibration. About 70 minutes on Apple MPS (M5). The
result is the same size as the pruned model, 393 MB in FP16.

### Exporting the question-based model to ONNX

`step3_export_onnx.py` exports the full `DecisionModel` with the five inputs laya's `ONNXAgent` expects —
`input_ids`, `attention_mask`, `marker_pos`, `marker_mask`, `qtype` -> `logits`, `act_logits`. By default
(`--quant weight8`) weights are stored as int8 — MatMulNBits, 8 bits, blocks of 128, the embedding table int8 per row
— and `accuracy_level=4` tells ONNX Runtime to do the matrix math in int8 as well. `--accuracy-level 0` leaves the
math in float, as earlier exports did: then every call first turns all the weights back into float32, so a short
command costs about as much as a long one. `--quant weight4` stores 4-bit weights instead (~154 MB). `--quant dynamic`
is onnxruntime's `quantize_dynamic`, which also squeezes activations into int8 at run time. That one is kept only for
comparison; see the results. `--questions` picks the question file the bundle ships with.

`export/` ends up holding `laya.onnx` (the graph, ~1 MB), `laya.onnx.data` (the 8-bit weights, ~211 MB), the
tokenizer, `rl_agent_config.json` (calibrated temperatures), `finetune_summary.json` (laya's ask-again thresholds),
`car_questions.json` and `export_report.json`. Keep the two model files side by side: `laya.onnx` points at
`laya.onnx.data` by name. ONNX Runtime maps the weight file instead of copying it, which halves the RAM (see the
results). `--single-file` puts everything back into one `laya.onnx`; `--keep-fp32` keeps the FP32 graph as well.

### Running in the browser

`web_browser/onepass.js` and `web_browser/lyra.js` are a JavaScript port of the whole pipeline:

- **Tokenizer** — about 100 lines of Gemma BPE. Added tokens first, `" "` -> `▁`, Metaspace (prepend, split),
  merges by rank, byte fallback. Builds from `tokenizer.json` in ~60 ms.
- **Model** — ONNX Runtime Web 1.30.0 on WASM. Four threads when the page is cross-origin isolated; `serve.py` sends
  the headers that allow it. Any other static server works too, just single-threaded. The page fetches the graph and
  the weight file and hands the weights over as `externalData`.
- **Runtime** — the same rules as `onepass.py`: numbers, steps, the ask-again margin.
- **Prompt**, for the question-based model only — laya's sequential layout, `[CLS] choice question: <instructions>
  [SEP] [MASK] opt0 [MASK] opt1 … [SEP] <command> [SEP]`, same 256-token head budget, same 48-token cap per option.

Want proof it matches Python? Run `make_reference.py --model export_v5c_int8`, then open
http://127.0.0.1:8081/web_browser/?selftest. It compares the page against `reference.json`: all 1,140 token sequences
are identical, and 1,089 of 1,095 commands get the same answer. The other six are close calls. ONNX Runtime Web does
the math in float where the native one uses int8, so a lead near the ask-again margin can land on either side of it (four
of the six), and two torn ones flip ("ขยับไป 24 หน่อย", "ดับไฟเดย์ไลท์หน่อย"; the car asks again either way).

### Deciding, and when to ask again

The one-pass model gives every one of its 41 answers a probability. The best one wins. If a number was said, the rule
in `eval_laya.py` reads it from the text, and 1–10 degrees counts as a step, not a setting. When the winner leads the
next answer by less than 0.15, the car should ask again instead of acting. `onepass.py gate` picks that margin on
`dev_commands.tsv`: the largest one that asks again about at most 5 right answers.

The question-based model takes two calls at most. First the control question. Then, for temperature or fan, the number
gets read straight from the text by a rule; anything else gets only that control's payload question. `runtime.py` has
two gates for it:

- **margin** (default) — ask again when the best option beats the runner-up by less than 0.5 (`ASK_AGAIN_MARGIN` in
  `common.py`), for control or payload. In other words, only when the model is genuinely torn.
- **laya** — ask again when laya's confidence falls below the threshold it fitted during calibration (0.98 for the
  control question, 0.995 for 3–5 option payload questions). Available in `runtime.py` and with
  `web_test/server.py --gate laya`.

Why margin wins by default: laya fitted those thresholds on calibration items drawn from the very same templates as
the training data — items the model gets right almost every time — so they came out absurdly strict. After
temperature scaling every confidence lands somewhere between 0.97 and 0.99, and perfectly good answers got re-asked
on noise. "เปิดฝาหลัง" scored 0.9804 against a 0.9816 line.

## Results

### One pass (the current model)

Even with [short questions](#shorter-questions) most of the work is reading questions: 46 + 21 tokens in two calls for a
command of about 8 tokens. `onepass.py` reads **only the command, once**. It keeps the first 11 of the encoder's 22
layers, averages the token vectors, and one linear layer picks one of 41 (control, payload) answers such as
`windows_all|OPEN`. Numbers are still read by rule. New controls add answers, not tokens, so they cost no time, but they
do need training: this model can't be asked a question it hasn't seen.

The starting point is the short-question model trained with label smoothing (`laya_finetuned_v4b`). The training data
is the same 4,448 sentences plus what a model that can't read the question has to be shown:

- **240 temperature steps** like "ลดแอร์ 2 องศา" / "raise it 2 degrees", where the number is a step and the answer is the
  direction. Without them (`--no-steps`) three of the 18 steps in `dev_steps.tsv` went the wrong way.
- **913 sentences that aren't commands** (`train_offtopic.py`): small talk, orders, prices, times, scores, games, and
  "open / close / more" said about things the car doesn't have. Without them (`--no-offtopic`) nearly any number became a
  fan level ("มา 5 คนครับ") and "ก้าวซ้าย" (step left) opened the tailgate.
- **1,001 commands in casual words** (same file): "I'm sweating back here", "make it 22". With the off-topic sentences
  alone the model grew too careful and ignored commands like these.
- **176 sentences about seat ventilation without a level**: "เปิดพัดลมเบาะ", "turn on the driver seat fan". In the
  4,448 every "on" names a level and only "off" doesn't, so without them (`--no-seat`) switching the seat fan on came
  out as off. Now it means low.

Three seeds were trained and the one with the most right answers on `dev_commands.tsv` was picked. No test sentence is in
the training data. All columns are the 8-bit ONNX exports; whole command right:

| | short questions (v4b) | `--no-offtopic --no-seat` (seed 2) | `--no-seat` (seed 3) | **current model** (seed 3) | seeds 1 / 2 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `eval_fresh.tsv` (184), mixed new sentences | 168 | 170 | 173 | **173** | 172 / 172 |
| `eval_steps.tsv` (24), "2 degrees warmer" | 23 | 23 | 23 | 23 | 24 / 23 |
| `eval_numbers.tsv` (38), "let's go with 23" | 34 | 36 | 37 | **38** | 36 / 38 |
| `eval_seat_on.tsv` (24), "turn on the seat fan" | 13 | 9 | 1 | **24** | 24 / 24 |
| the six older sets (288) | 283 | 283 | 284 | 282 | 284 / 285 |
| `dev_commands.tsv` (148), used for picking | 139 | 140 | 146 | 142 | 141 / 140 |
| `eval_fresh.tsv`: wrong and doesn't ask | 9 | 11 | 9 | 8 | 6 / 7 |
| `eval_fresh.tsv`: right but asks again | 1 | 7 | 1 | 5 | 2 / 3 |
| model size | 212 MB | 132 MB | 132 MB | **132 MB** | |

And what it does with sentences that aren't commands, where the only right answer is nothing. Acts without asking:

| | short questions (v4b) | `--no-offtopic --no-seat` (seed 2) | `--no-seat` (seed 3) | **current model** (seed 3) | seeds 1 / 2 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`eval_gowajee.tsv` (456)**, real people's requests to a speaker | 66 | 241 | 3 | **1** | 1 / 1 |
| `eval_chatter.tsv` (81), talk in a car | 12 | 29 | 0 | **0** | 0 / 0 |

The older sets one by one, for the current model: `eval_commands.tsv` 89 / 89, `eval_heldout.tsv` 50 / 52,
`eval_updown.tsv` 58 / 59, `eval_aircon_mode.tsv` 28 / 28, `eval_seat_vent.tsv` 16 / 17, `eval_media.tsv` 41 / 43.

The table can be redone with `score` and, for the first column, `baseline` on a question-based export:

```bash
F=(eval_fresh.tsv eval_steps.tsv eval_numbers.tsv eval_seat_on.tsv eval_gowajee.tsv eval_chatter.tsv)
python onepass.py score export_v5c_int8 $F
python step3_export_onnx.py --src laya_finetuned_v4b --out export_v4b_int8 --questions questions/v4_short.json
python onepass.py baseline export_v4b_int8 $F
```

The order things were done in matters for how far to trust this. Each of these sets was written before the training
sentences it checks: `eval_fresh.tsv` and `eval_steps.tsv` before any one-pass training, `eval_chatter.tsv` before the
off-topic sentences, `eval_numbers.tsv` before the number ones and `eval_seat_on.tsv` before the seat ones. But
`eval_fresh.tsv` has been scored for several versions by now, and one miss ("ขอลมเบอร์ 4") is what prompted the number
sentences, so it is no longer untouched.

The seat sentences weren't free: `dev_commands.tsv` went from 146 to 142 and the older sets from 284 to 282. Seeds alone
move those numbers about as much, so part of it may be luck.

The gain is speed: a median of about **3 ms** per command against about 30 ms on the same Mac (CPU, 4 threads), roughly
10x, and 20–40 ms in the browser with 4 threads. The probabilities are flatter than the question-based model's, so the ask-again
margin is 0.15 here against 0.5 there.

Known misses, all without asking again:

| command | expected | got |
| :--- | :--- | :--- |
| The fan is blowing too hard | `climate/fan_mode` down | up |
| Leave the windows where they are now | `windows_all` STOP | OPEN |
| ไฟวิ่งกลางวันไม่ต้องเปิดแล้ว | `drl` off | on |
| เพลงเบาไป ไม่ได้ยินเลย | `media` volume_up | volume_down |
| เล่นเพลงต่อจากเมื่อกี้เลย | `media` play | previous |
| Max ventilation on the passenger seat | `seat_vent_passenger` high | low |
| Blow harder | `climate/fan_mode` up | nothing |

Asking for the strongest seat ventilation without the word "high" often gives low, and "stop there" without a word for
stop often does nothing. "เอากระจกลง" (windows down) does nothing and asks again, though "ลดกระจกลง" works.

### Pruning (English + Thai, `--min-count 20`, macOS, tokenizers 0.22)

| | original | pruned |
| :--- | ---: | ---: |
| vocab | 256,000 | 104,761 |
| BPE merges | 580,604 | 303,214 |
| params | 322 M | 206 M |
| `model.safetensors` (FP16) | 644 MB | 393 MB |
| `tokenizer.json` | 34 MB | 7.0 MB |
| tokenizer RAM, load peak | +405 MB | +194 MB |
| tokenizer RAM, live heap | 77 MB | 31 MB |

Nothing the car cares about changed. All 107 test commands (221 strings counting lower/upper case) tokenize exactly as
before — though those are force-kept, so that mostly proves the merges still work. The independent checks:
11,327 / 11,327 numbers (0–10,000, Thai digits, glued to Thai, decimals, `%`, `°C`, `kW`), 47,622 / 47,622 pure-Thai
runs from Wikipedia, and 99.8% of English word occurrences in wikitext-103 test. What changed there? Rare names and
Spanish words. Every kept embedding row is byte-identical to its source.

Want it smaller? Raise `--min-count` and pay in English:

| `--min-count` | vocab | est. 8-bit | English words that tokenize differently |
| ---: | ---: | ---: | ---: |
| 3 | 123k | ~210 MB | 0.04% |
| **20** (default) | **105k** | **~196 MB** | **0.22%** |
| 100 | 79k | ~178 MB | 1.4% |
| 300 | 56k | ~160 MB | 4.3% |
| 1000 | 34k | ~144 MB | 11.6% |

There's a floor, though. The non-embedding part alone is ~125 M params, about 120 MB in 8 bits. Getting to ~140 MB
would take a vocab under ~30k, and by then most English words split.

## The question-based model

What the demo ran before. Its results stay here because the one-pass model starts from it, and because it can still be
asked a question it wasn't trained on. "Fine-tuned" below is the model with the full questions (v3).

### Fine-tuned vs zero-shot (CPU, fp32)

| | pruned, zero-shot | fine-tuned |
| :--- | ---: | ---: |
| familiar sentences: control | 69.7% | 100% |
| familiar sentences: whole command | 60.7% | 100% |
| **unseen sentences: control** | 53.8% | **96.2%** (50 / 52) |
| **unseen sentences: whole command** | 40.4% | **94.2%** (49 / 52) |
| unseen: Thai / English control | 50% / 58% | 96% / 96% |
| latency, runtime path | ~100 ms | ~100 ms |

Three unseen sentences still go wrong, the same three as with the v2 model:

| command | expected | got |
| :--- | :--- | :--- |
| ช่วยเปิดแอร์ให้หน่อย ร้อนจัง | `climate/mode` on | `climate/temperature` |
| Blow harder | `climate/fan_mode` up | `media` |
| It's too loud | `media` volume_down | `media` volume_up |

### Phrase-family test sets (CPU, fp32 / ONNX 8-bit)

Phrasings the v2 model got wrong, plus new ones written for each pattern. None of these sentences is in the training
data, not even with a polite word around it; the patterns are, with other words.

| set | what it tests | pruned, zero-shot | fine-tuned | ONNX 8-bit |
| :--- | :--- | ---: | ---: | ---: |
| `eval_updown.tsv` (59) | ขึ้น/ลง, up/down: tailgate up = open, window up = close; single windows | 45.8% | 98.3% | 98.3% |
| `eval_aircon_mode.tsv` (28) | "เปิดแอร์" = on, "แอร์ออโต้" = auto, off | 32.1% | 96.4% | 96.4% |
| `eval_seat_vent.tsv` (17) | off / low / high, "medium" = low | 47.1% | 100% | 94.1% |
| `eval_media.tsv` (43) | previous track, song names, requests the car can't do, filler words | 46.5% | 95.3% | 95.3% |

Still wrong (whole command, fine-tuned):

| command | expected | got |
| :--- | :--- | :--- |
| เอากระจกลง | `windows_all` OPEN | CLOSE, margin 0.15: the car asks again |
| No more AC | `climate/mode` off | `climate/temperature`, margin 0.42 (0.59 in ONNX) |
| ขอเพลง ฝนตกไหม | `media` play | `none` (the song name reads like "will it rain?") |
| แรนด้อมเพลง | `none` (shuffle isn't a payload) | `media` volume_down |
| Driver seat cooling on full | `seat_vent_driver` high | right in fp32 by a margin of 0.01; off in ONNX: asks again |

The data changes were made after looking at these sets (four training runs), so the numbers are on the optimistic
side; the unseen set above was never used that way.

All the confident mistakes get through the margin gate. The laya gate is no help either: with this model's fitted
thresholds (0.994 for the control question) every command falls below the line:

| (ONNX, Python) | margin gate | laya gate |
| :--- | ---: | ---: |
| unseen commands that ask again (control or payload) | 0 / 52 | 52 / 52 |
| unseen wrong controls caught | 0 / 2 | 2 / 2 |
| familiar commands that ask again | 0 / 89 | 89 / 89 |
| phrase-family commands that ask again | 2 / 147 | 147 / 147 |

So neither gate is a safety net yet. The thresholds swing from run to run (0.98 for v2's control question), being
fitted on 400 calibration items the model nearly always gets right. Mistakes like these get fixed with training data,
not thresholds.

### ONNX and the browser (Mac)

| | torch FP32 | ONNX FP32 | 8-bit weights, float math | **8-bit weights, int8 math** (default) | 4-bit weights, int8 math | dynamic INT8 (v2) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| file | 393 MB (FP16) | 786 MB | 212 MB | **212 MB** | 154 MB | 208 MB |
| max logit difference vs torch | — | 0.0001 | 3.1 | 2.3 | 20.5 | 5.9 |
| answers that flip vs torch, export check (122 rows) | — | 0 | 0 | 2 | 13 | — |
| logit change between ORT optimization levels | — | 0 | 0.0001 | 4.5 | 3.4 | up to ~9 |
| unseen control / whole command | 96.2% / 94.2% | — | 96.2% / 94.2% | 96.2% / 94.2% | 98.1% / 96.2% | 96.2% / 94.2% |
| all 288 eval commands: decisions unlike torch | — | — | 1 | **0** | 5 | — |
| browser vs Python, 288 eval commands | — | — | 288 / 288 same | 286 / 288 (see below) | — | 6 of 141 differ |
| latency, runtime path, native CPU | ~112 ms | ~121 ms (v2) | ~224 ms | **~159 ms** | ~102 ms | ~101 ms |

The dynamic INT8 column and the FP32 latency were measured on the v2 model (same architecture and size); the rest
on the current one. Latency is `eval_laya.py`'s median over 30 commands, all cores of an M5.
The 2 rows that flip in the int8 export check are one windows command answering the seat-level and music
questions, which the runtime never asks it.

Dynamic INT8 started out as the default. It lost the job because its answers depend on which runtime you ask.
Quantizing activations on the fly makes the low-ranked logits swing: one option on one control question came out as
-3.3, -9.6 or -4.1 depending on ORT build and optimization level, against -12.2 in FP32. The top answer usually
survived. Margins, confidences and 6 of 141 browser answers didn't.

8-bit weights with float math stay close to FP32 and give the same answers everywhere, but they're the slowest of
the lot: every call first turns all the weights back into float32, so a 10-token command pays for 206 M parameters as
much as a long one. With `accuracy_level=4` MatMulNBits does the math in int8 and the cost follows the tokens. On
the eval sets it decides exactly like torch, one better than float math ("Driver seat cooling on full", torn either
way).

Two catches. ONNX Runtime Web ignores `accuracy_level` and does float math, so the browser's self-test shows the two
commands where float and int8 disagree: that seat command, and "No more AC", which asks again natively (margin 0.40)
but not in the browser (0.59). And int8 answers depend a little on which kernels run: the same graph at ORT's basic
optimization level gives logits up to 4.5 apart. 4-bit weights are faster again but move five decisions: two from wrong to right, two from right to wrong.

RAM, the whole Python runtime (`runtime.py`: tokenizer + session), 8-bit weights, fresh process:

| | weights inside `laya.onnx` | weights in `laya.onnx.data` (default) |
| :--- | ---: | ---: |
| private RAM after load | +640 MB | **+300 MB** |
| private RAM after 24 commands | +660 MB | **+330 MB** |
| resident (RSS) after 24 commands | +830 MB | +620 MB |
| peak RSS of the process | 880 MB | 670 MB |

With the weights inside the graph, ONNX Runtime reads the whole protobuf into memory and then copies every weight
into its own buffers. With a separate weight file it maps the file instead. Speed is the same. Mapped pages count toward RSS once they're touched, but they're clean pages of a file on
disk that the OS can drop and read again. They aren't private memory.

Of the ~300 MB that's left, ~160 MB is torch + transformers, which `laya.load` imports even for the ONNX backend.
The tokenizer takes ~90 MB and the ONNX Runtime session ~50 MB. A device build has no torch, so expect roughly
140 MB private plus the 211 MB mapped file. Converting to the ORT format didn't help on macOS. The real number has
to come from ONNX Runtime Mobile on the real thing.

The browser gains as well. ONNX Runtime Web's WASM memory ends at 269 MB with the separate weight file, against 550 MB
with one file, and WASM memory never shrinks once it has grown.

In the browser, `?selftest` reports 389 / 389 token sequences, 288 / 288 prompts and 288 / 288 answers identical to
Python for the float-math export, with probabilities at most 0.0001 apart; 286 / 288 for the int8-math one (above).
Same 96.2% / 94.2% on the unseen set (v2 took a median of ~455 ms per command on WASM).

### Shorter questions

Most of a call's work is reading the question, not the command. The v3 control question is 189 tokens and the
payload questions 32–70, while a spoken command is a median of 7 tokens. With int8 math the cost follows the tokens,
so `questions/v4_short.json` keeps the same controls and payloads but cuts every question down to its labels: the
control options are one or two words (`ac`, `temperature`, `fan`, `windows`, `driver seat`, `music`, `other` …,
mapped to the car's keys by `label_to_key`), the payload options are the bare payload keys, and the instruction is a
word or two ("car control", "windows"). No descriptions, no Thai hints — Thai words split into 3–4 tokens each, so
one Thai word per control already doubles the control question to 86 tokens.

The model is retrained from the same 4,448 sentences; only the question text in each row changes:

```bash
python gen_train_data.py --questions questions/v4_short.json --out data_v4
python step2_finetune.py --data data_v4/train.jsonl --eval data_v4/val.jsonl --out laya_finetuned_v4
python step3_export_onnx.py --src laya_finetuned_v4 --out export_v4 --questions questions/v4_short.json
python eval_laya.py --questions questions/v4_short.json --models v4=laya_finetuned_v4 v4_onnx=export_v4/laya.onnx
```

| | v3 questions | **v4 short questions** |
| :--- | ---: | ---: |
| control question, tokens (`eval_laya.py` head report) | 189 | **38** |
| payload questions, tokens | 32–70 | **10–24** |
| training on Apple MPS (M5) | ~70 min | ~23 min |
| pruned, zero-shot: unseen control / whole command | 53.8% / 40.4% | 40.4% / 26.9% |
| `eval_commands.tsv` (89), whole command | 100% | 100% |
| **`eval_heldout.tsv` (52), control / whole command** | 96.2% / 94.2% | **96.2% / 96.2%** |
| `eval_updown.tsv` (59) | 98.3% | 98.3% |
| `eval_aircon_mode.tsv` (28) | 96.4% | 100% |
| `eval_seat_vent.tsv` (17) | 100% | 100% |
| `eval_media.tsv` (43) | 95.3% | 97.7% |
| ONNX 8-bit, int8 math: decisions unlike torch (288) | 0 | 0 |
| latency, runtime path, 8-bit int8 math | ~159 ms | **~44 ms** |
| latency, 8-bit float math / 4-bit int8 math | ~224 / ~102 ms | ~145 / ~33 ms |

Zero-shot the short questions are much worse — the descriptions carried the meaning — but after fine-tuning the
labels are just names, and nothing got worse: no command the v3 model got right goes wrong. "It's too loud",
"No more AC" and "ขอเพลง ฝนตกไหม" come out right now; "Blow harder" goes to `none` instead of `media`. The 4-bit
export of the short model loses five commands (two ลง windows to CLOSE, "I'm freezing" to cooler), so 8 bits stays
the default. Float math gains little from short questions (~145 ms): it pays for the weights, not the tokens.

One thing did get worse: the short model is sure of itself. Its fitted temperature is 0.99 against v3's 2.8, every
wrong answer comes with a margin of 1.0, and the margin gate now catches none of them. "เอากระจกลง" (windows down,
expected OPEN) asked again with v3 and closes the window with v4. Counted as wrong answers the car acts on without
asking again, v4 has 4 of 288 against v3's 5.

## Take these numbers with salt

The familiar set is nearly a copy of the training data — 100% there means little. The "unseen" paraphrases never
appear in training as written, but the phrase bank teaches their words on purpose (ท้ายรถ, boot, moonroof), and 22 of
the 52 sit inside a longer training sentence ("เปิดหลังคาซันรูฟเลย"). That score is optimistic. `eval_fresh.tsv`,
`eval_numbers.tsv`, `eval_seat_on.tsv` and `eval_chatter.tsv` have no such overlap; trust those more.

Worse: apart from the Gowajee transcripts everything here was typed by one person. Real recognizer output has odd
spacing, numbers spelled out as words, and outright mishearings. "เบาแอ" (a typo for "เบาแอร์") currently does nothing,
"เบาแอร์" is torn (fan down, and the car asks again), and "หรี่แอร์" turns the A/C on. Record 100–200 real commands, keep
them as a new unseen set, and only then trust this in a car.

## How we got here (zero-shot experiments)

Before fine-tuning we spent a while on the question wording. The old question files are gone; this is what they
taught us. Numbers marked "with Chinese" were measured before Chinese was removed, on Thai / English / Chinese sets.

- **Fewer options beat more.** With 20 controls the 256-token head budget overflowed and laya cut every option to 12
  tokens. Dropping 6 unused controls (20 -> 14 options) took unseen control accuracy from 45% to 59% (with Chinese).
  Every extra control costs something. Adding many more later means fine-tuning again, or laya's
  `predict_tournament` (options answered in small groups, winners in a final round).
- **Thai hints in the option text help.** Thai went from 22% to 38% on the familiar set (Chinese hints were in there
  too). They lifted the level question but hurt on/off, so on/off stayed English.
- **Asking for the group first hurt.** "Group, then control" scored 36% vs 40% with English options and 35% vs 49%
  with hints (with Chinese). A `settings` group swallowed almost everything, and the second question can't rescue a
  wrong group. `eval_laya.py` still supports the layout (`group` + `controls`), in case it does better after
  fine-tuning.
- **Two extra controls cost little.** Adding `media` and `open_app` barely moved the old intents: 65.5% vs 60.7% on
  familiar, 59.1% vs 61.4% on unseen (with Chinese).
- **Dropping Chinese helped Thai and English a bit.** Control went from 60.7% to 69.7% (familiar) and 51.9% to 53.8%
  (unseen), whole command on unseen from 34.6% to 38.5%, and it saved ~18 MB plus ~22 MB of tokenizer RAM. Oddly,
  the level question needed its Chinese hints even for Thai and English (5/6 -> 1/6 without them). Thai wording
  ("ระดับต่ำ / กลาง / สูง") brought it back to 4/6.
- **Label wording matters, a little.** `aircon` beat `climate/mode` on familiar (control 56% -> 63%, with Chinese)
  and tied on unseen. `ac` was close behind. `qi_charging` lost to `wireless_charging` every time.

## Gotchas

- `AutoModel` / `AutoTokenizer` on the Laya repo root fail. It's a custom `laya` checkpoint (`LayaTypedDecisions`)
  with the tokenizer in `tokenizer/` and the encoder config in `encoder/`.
- Gemma marks word starts with `▁` (U+2581), not a space. Filter on `" "` and you drop almost every English word.
- Prune the tokenizer too, not just the embedding — otherwise token ids run off the end of the new table.
- The decision comes from the Laya head (2 transformer layers + option scorer + act head), which needs
  `input_ids, attention_mask, marker_pos, marker_mask, qtype`. Export only the encoder and you can't decide anything.
- The head is `nn.TransformerEncoderLayer`. In eval mode it takes a fused fast path
  (`aten::_transformer_encoder_layer_fwd`) that ONNX can't export; `step3_export_onnx.py` switches it off with
  `torch.backends.mha.set_fastpath_enabled(False)`.
- Dynamic INT8 gives runtime-dependent answers. Use 8-bit weights.
- The tokenizer splits on added tokens (`<bos>`, `\n`, runs of tabs …) before normalizing, and every piece in between
  gets its own `▁`. A port that skips this goes wrong on text with newlines.
- ONNX Runtime Web `import()`s its `.mjs` from `env.wasm.wasmPaths`. Make that an absolute URL, not `vendor/`.
- Download the bundle with `snapshot_download(..., local_dir=...)`. In the default Hugging Face cache every file is a
  symlink into its own blob folder, and ONNX Runtime refuses the `.onnx.data` file because it "escapes" the folder the
  `.onnx` resolves to.
- Weights inside the `.onnx` cost ~2x their size in RAM at load. Keep them in a separate file
  (`save_as_external_data=True`). ONNX Runtime Web won't find that file by itself: pass it as `externalData`.

## Next

- [ ] record 100–200 real driver commands through the real speech recognizer, as a new unseen set
- [ ] add the phrasings that fail today — "เบาแอร์ / ลดแอร์ / หรี่แอร์" (decide first: weaker fan or warmer?), common
  misspellings like "แอ", "blow harder", the strongest seat ventilation without "high" — then retrain
- [ ] refit the ask-again gate on real commands
- [ ] measure latency and RAM on the target device with ONNX Runtime Mobile

Done so far: vocab pruned with identical answers, questions tuned (v2), Chinese dropped (`--langs en,th,zh` brings it
back), fine-tuned, v3 questions and data for up/down, A/C auto, two-level seats and music, short questions
(`questions/v4_short.json`), one pass over the command alone (about 10x faster, and it leaves small talk alone), seat
ventilation without a level, running 100% in the browser, and a public demo: the model on Hugging Face, the page on
GitHub Pages, cached in the browser after the first visit.

## Layout

```
lyra-car-assistant/
  run.sh  requirements.txt  common.py
  step0_download.py  step1_prune_vocab.py  check_step1.py  eval_laya.py
  train_phrases.py  gen_train_data.py  step2_finetune.py  step3_export_onnx.py  runtime.py
  web_browser/           # onepass.js + lyra.js + index.html + config.js + serve.py + fetch_vendor.py + make_reference.py
                         #   + build_pages.py + coi-sw.js (GitHub Pages)
  .github/workflows/     # pages.yml: builds and deploys the GitHub Pages demo
  web_test/              # server.py + index.html
  keep_text.txt  test_commands.txt  car_questions.json  eval_commands.tsv  eval_heldout.tsv
  eval_updown.tsv  eval_aircon_mode.tsv  eval_seat_vent.tsv  eval_media.tsv
  onepass.py  train_offtopic.py  eval_fresh.tsv  eval_steps.tsv  eval_numbers.tsv  eval_seat_on.tsv
  eval_gowajee.tsv  eval_chatter.tsv
  dev_commands.tsv  dev_steps.tsv  dev_numbers.tsv  dev_seat_on.tsv  dev_gowajee.tsv
  questions/             # v1_controls.json, v2_media_apps.json, v4_short.json
  cache/                 # git-ignored: HF downloads, test text, token counts, manifest.json
  laya_pruned_enth/      # git-ignored: pruned checkpoint
  data/                  # git-ignored: train.jsonl, val.jsonl (re-create with gen_train_data.py)
  laya_finetuned_enth/   # git-ignored: fine-tuned checkpoint + finetune_summary.json
  laya_finetuned_v4b/  laya_finetuned_v5c_s3/      # git-ignored: where the one-pass model starts, and the model itself
  export_v5c_int8/       # git-ignored: laya_onepass.onnx + .data (8-bit) + laya_onepass.json + tokenizer — the bundle on Hugging Face
  export/                # git-ignored: the question-based bundle, laya.onnx + laya.onnx.data (8-bit) + tokenizer + configs
  web_browser/vendor/    # git-ignored: onnxruntime-web (fetch_vendor.py); web_browser/reference.json too
  _site/                 # git-ignored: the GitHub Pages build (build_pages.py)
```

The model builds on Laya (Apache-2.0, Convai Innovations); the pruned checkpoint keeps the upstream README.
