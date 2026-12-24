// onepass.js -- the one-pass Lyra (onepass.py) in the browser. The model reads only the command, once, and picks one
// of the "control|payload" answers in laya_onepass.json. Same rules as decide() in onepass.py, and the same result
// fields as CarAssistant in lyra.js, so index.html shows both.
//
// Used when config.js has onePass: true: the GitHub Pages demo (build_pages.py), and serve.py --model FOLDER for a
// one-pass export.
// Needs ONNX Runtime Web loaded as the global `ort`.

import { bundleFiles, GemmaBPE, NUMERIC, readNumber } from "./lyra.js";

const NUMBER = "#";                                        // "climate/temperature|#": a number was said
const STEPS = { "climate/temperature": [1, 10] };          // = onepass.py: "raise it 2 degrees" is a step, not a setting
const round1 = (x) => Math.round(x * 10) / 10;
const round4 = (x) => Math.round(x * 1e4) / 1e4;

export class OnePassAssistant {
  static async load({ base, onProgress = () => {}, cache = null }) {
    const { open, read, getJson } = await bundleFiles(base, cache);
    onProgress("tokenizer");
    const [tj, tcfg, meta] = await Promise.all(
      ["tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "laya_onepass.json"].map((p) => getJson(p)));
    if (typeof meta.ask_again_margin !== "number") throw new Error("laya_onepass.json has no ask_again_margin: run onepass.py gate on the export");
    const tok = new GemmaBPE(tj, tcfg);

    onProgress("model", 0);
    const files = await Promise.all([open("laya_onepass.onnx"), open("laya_onepass.onnx.data")]);
    for (const o of files) if (!o.r.ok) throw new Error(`${o.url}: HTTP ${o.r.status}`);
    const total = files.reduce((n, o) => n + (Number(o.r.headers.get("Content-Length")) || 0), 0);
    const fromCache = files.every((o) => o.cached);
    let got = 0;
    const [graph, data] = await Promise.all(files.map((o) => read(o, (n) => {
      got += n;
      onProgress("model", total ? got / total : 0, got, fromCache);
    })));

    onProgress("session");
    const session = await ort.InferenceSession.create(graph, {
      executionProviders: ["wasm"], graphOptimizationLevel: "all", externalData: [{ path: "laya_onepass.onnx.data", data }] });
    return new OnePassAssistant({ tok, meta, session, modelBytes: got });
  }

  constructor({ tok, meta, session, modelBytes }) {
    Object.assign(this, { tok, session, modelBytes, classes: meta.classes, margin: meta.ask_again_margin, gate: "margin", onePass: true });
  }

  async probabilities(text) {
    const ids = [this.tok.clsId, ...this.tok.encode(text), this.tok.sepId], n = ids.length;
    const { logits } = await this.session.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, n]),
      attention_mask: new ort.Tensor("int64", new BigInt64Array(n).fill(1n), [1, n]) });
    const z = Array.from(logits.data), max = Math.max(...z), e = z.map((x) => Math.exp(x - max));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / sum);
  }

  async decide(text) {
    text = text.trim();
    const t0 = performance.now(), p = await this.probabilities(text), ms = round1(performance.now() - t0);
    const best = p.indexOf(Math.max(...p));
    let [control, payload] = this.classes[best].split("|"), source = "same answer as the control";
    let chosen = [best], ignored = [];
    if (control in NUMERIC) {
      const n = readNumber(text, control), range = STEPS[control];
      const same = p.map((_, i) => i).filter((i) => this.classes[i].startsWith(control + "|"));
      const step = !!range && n !== null && n >= range[0] && n <= range[1];
      const isNumber = (i) => this.classes[i].endsWith("|" + NUMBER);
      if (n !== null && !step) {
        payload = n; chosen = same; source = "number read by rule";
      } else if (step || payload === NUMBER) {
        chosen = [same.filter((i) => !isNumber(i)).reduce((a, i) => (p[i] > p[a] ? i : a))];
        payload = this.classes[chosen[0]].split("|")[1];
        if (step) { ignored = same.filter(isNumber); source = `step of ${n}: direction only`; }
      }
    }
    if (payload === "-") payload = null;
    const rest = Math.max(...p.filter((_, i) => !chosen.includes(i) && !ignored.includes(i)));
    const mine = chosen.reduce((s, i) => s + p[i], 0), lead = Math.max(0, mine - rest), ask = lead < this.margin;
    const top = p.map((v, i) => [this.classes[i].replace("|", " = "), round4(v)]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    return {
      text, action: control === "none" ? null : { [control]: payload },
      ask_again: ask, ask_again_reasons: ask ? [`best answer leads by ${lead.toFixed(3)} < ${this.margin}`] : [], gate: this.gate,
      control, control_label: control, control_confidence: round4(mine), control_threshold: null,
      control_margin: round4(lead), control_top: top,
      control_probabilities: Object.fromEntries(p.map((v, i) => [this.classes[i].replace("|", " = "), v])),
      payload, payload_source: payload === null ? null : source,
      payload_confidence: null, payload_threshold: null, payload_margin: null, payload_top: null,
      ms: { total: ms }, tokens: this.tok.tokens(text),
    };
  }
}
