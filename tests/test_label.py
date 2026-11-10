import json
import threading
import urllib.error
import urllib.request

from label_ui import server as S


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), method="POST")
    return urllib.request.urlopen(req).read()


def test_30_judgments_30_lines_and_undo(tmp_path):
    tasks = [{"qid": f"q{i}", "cid": None, "kind": "link", "order": i, "number": "1", "answer": "a", "block_text": "b"}
             for i in range(30)]
    jp = tmp_path / "j.jsonl"
    srv = S.make_server(tasks, jp, "link", tmp_path, port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for i in range(30):
            _post(port, "/api/judge", {"qid": f"q{i}", "grade": "y" if i % 2 else "n", "session": "t"})
        assert len(jp.read_text(encoding="utf-8").splitlines()) == 30
        assert len(S.effective(jp)) == 30
        _post(port, "/api/undo", {"session": "t"})
        live = S.effective(jp)
        assert len(live) == 29 and live[-1]["qid"] == "q28"
        assert len(jp.read_text(encoding="utf-8").splitlines()) == 31  # append-only
        try:
            _post(port, "/api/judge", {"qid": "q0", "grade": "3"})
            raise AssertionError("bad grade accepted")
        except urllib.error.HTTPError as e:
            assert e.code == 400
        t = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tasks").read())
        assert sum(x["done"] for x in t["tasks"]) == 29
    finally:
        srv.shutdown()
