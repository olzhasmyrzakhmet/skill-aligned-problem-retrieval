"""Stdlib labelling UI. kinds: link (y/n), method (y/n), gold (0 2 3 x b). Append-only JSONL with undo.

    python -m label_ui.server --kind link          # http://127.0.0.1:8765
Judgments: data/gold/judgments.jsonl, one line per action: {"kind","qid","cid","grade","sec","ts","relabel","session"};
an undo appends {"undo": true, "kind", "session"} and cancels the latest live judgment of that session.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
GRADES = {"link": "yn", "method": "yn", "gold": "023xb"}
_LOCK = threading.Lock()


def effective(path: Path) -> list[dict]:
    """Replay the JSONL: undo markers remove the latest live judgment of the same session+kind."""
    live: list[dict] = []
    if not path.exists():
        return live
    for ln in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if r.get("undo"):
            for i in range(len(live) - 1, -1, -1):
                if live[i]["session"] == r["session"] and live[i]["kind"] == r["kind"]:
                    del live[i]
                    break
        else:
            live.append(r)
    return live


def load_tasks(kind: str) -> list[dict]:
    """Task payloads for a kind (link: crop + block text + answer)."""
    from pilot import config as C
    t = pl.read_parquet(C.PILOT_DIR / f"tasks_{kind}.parquet").sort("order")
    items = pl.read_parquet(C.ITEMS_OUT).select("id", "number", "answer", "workbookId", "page", "solPage")
    blocks = pl.read_parquet(C.PILOT_DIR / "blocks.parquet").select("id", "block_text", "offset", "side", "verify")
    df = t.join(items, left_on="qid", right_on="id", how="left").join(blocks, left_on="qid", right_on="id", how="left")
    return df.to_dicts()


def make_server(tasks: list[dict], judg_path: Path, kind: str, crop_dir: Path, port: int = 8765) -> ThreadingHTTPServer:
    static = ROOT / "label_ui" / "static" / "index.html"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self._send(200, static.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/tasks":
                done = {(r["qid"], r.get("cid")) for r in effective(judg_path) if r["kind"] == kind}
                out = [{**t, "done": (t["qid"], t.get("cid")) in done} for t in tasks]
                self._send(200, json.dumps({"kind": kind, "grades": GRADES[kind], "tasks": out}, ensure_ascii=False).encode(),
                           "application/json")
            elif u.path.startswith("/crop/"):
                p = crop_dir / (Path(u.path).name)
                if p.exists():
                    self._send(200, p.read_bytes(), "image/webp")
                else:
                    self._send(404, b"", "text/plain")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            path = urlparse(self.path).path
            with _LOCK:
                if path == "/api/judge":
                    if body.get("grade") not in set(GRADES[kind]):
                        return self._send(400, b'{"error":"bad grade"}', "application/json")
                    rec = {"kind": kind, "qid": body["qid"], "cid": body.get("cid"), "grade": body["grade"],
                           "sec": body.get("sec"), "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                           "relabel": bool(body.get("relabel", False)), "session": body.get("session", "s0")}
                elif path == "/api/undo":
                    rec = {"undo": True, "kind": kind, "session": body.get("session", "s0"),
                           "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
                else:
                    return self._send(404, b"", "text/plain")
                judg_path.parent.mkdir(parents=True, exist_ok=True)
                with judg_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._send(200, b'{"ok":true}', "application/json")

    return ThreadingHTTPServer(("127.0.0.1", port), H)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="link", choices=list(GRADES))
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    from pilot import config as C
    srv = make_server(load_tasks(a.kind), ROOT / "data" / "gold" / "judgments.jsonl", a.kind, C.CROP_DIR, a.port)
    print(f"http://127.0.0.1:{a.port}  kind={a.kind}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
