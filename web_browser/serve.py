#!/usr/bin/env python3
"""
web_browser/serve.py  --  static file server for the in-browser page (no inference here)

Browsers won't fetch() files or WASM from file://, so the page needs some HTTP server. This one only
hands out files; the model runs in the browser. It:
  * serves just web_browser/, the model folder and the two eval .tsv files from the repo (everything else 404s)
  * sends Cross-Origin-Opener/Embedder-Policy headers, which let ONNX Runtime Web use several threads
  * listens on 127.0.0.1 only

Any static server works too (single-threaded WASM without those headers), e.g.
  python3 -m http.server 8081 --bind 127.0.0.1      then open http://127.0.0.1:8081/web_browser/

Usage:
  python web_browser/serve.py                 # http://127.0.0.1:8081/
  python web_browser/serve.py --port 8090
  python web_browser/serve.py --model export_v5c_int8      # another export folder, question-based or one-pass
"""
import argparse
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOWED_FILES = ("/eval_commands.tsv", "/eval_heldout.tsv")


class Handler(SimpleHTTPRequestHandler):
    model = "export"      # folder name in the repo
    config = None         # config.js for another model folder; None = the file in web_browser/
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript",
                      ".js": "text/javascript", ".wasm": "application/wasm", ".onnx": "application/octet-stream", ".data": "application/octet-stream",
                      ".json": "application/json", ".tsv": "text/tab-separated-values; charset=utf-8"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _route(self, serve):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self.send_response(302)
            self.send_header("Location", "/web_browser/")
            return self.end_headers()
        if ".." in path or not (path.startswith(("/web_browser/", f"/{self.model}/")) or path in ALLOWED_FILES):
            return self.send_error(404)
        if path == "/web_browser/config.js" and self.config:
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript")
            self.send_header("Content-Length", str(len(self.config)))
            self.end_headers()
            return None if self.command == "HEAD" else self.wfile.write(self.config)
        return serve()

    def do_GET(self):
        return self._route(super().do_GET)

    def do_HEAD(self):
        return self._route(super().do_HEAD)

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default="export", help="export folder in the repo to try (default: export)")
    args = ap.parse_args()
    model = args.model.strip("/")
    if os.path.basename(model) != model or not model.startswith("export"):
        ap.error("--model is the name of an export* folder in the repo")
    one_pass = os.path.exists(os.path.join(ROOT, model, "laya_onepass.onnx"))
    if model != "export":
        Handler.model = model
        Handler.config = ("window.LYRA_CONFIG = " + json.dumps(
            {"model": f"../{model}/", "examples": "../", "cache": None, "onePass": one_pass, "name": model}) + ";\n").encode()
    for need in (f"{model}/{'laya_onepass' if one_pass else 'laya'}.onnx", "web_browser/vendor/ort-wasm-simd-threaded.wasm"):
        if not os.path.exists(os.path.join(ROOT, need)):
            print(f"[!] missing {need}: run step3_export_onnx.py / web_browser/fetch_vendor.py first")
    print(f"[+] http://{args.host}:{args.port}/web_browser/  (static files only; the model runs in the browser)",
          flush=True)
    ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=ROOT)).serve_forever()


if __name__ == "__main__":
    main()
