"""Run with python -m preferences.server --data /shared/preference-data."""
import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .store import Store
from .tasks import PROFILES


def handler(store):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/":
                    self.send_file(Path(__file__).with_name("index.html"))
                elif url.path == "/api/state":
                    reviewer = parse_qs(url.query).get("reviewer", [""])[0]
                    with store.connect() as db:
                        rounds = [dict(r) for r in db.execute(
                            "SELECT * FROM rounds ORDER BY created DESC,id DESC")]
                        pairs = [dict(r) for r in db.execute(
                            """SELECT p.*,v.choice,v.comment FROM pairs p
                               LEFT JOIN votes v ON v.pair_id=p.id AND v.annotator=?
                               ORDER BY p.id""", (reviewer,))]
                        models = [dict(r) for r in db.execute(
                            "SELECT id,task,created FROM models ORDER BY id DESC LIMIT 10")]
                        text_comments = [dict(r) for r in db.execute(
                            "SELECT * FROM text_comments WHERE annotator=?", (reviewer,))]
                    self.send_json({"text_comments": text_comments, "rounds": rounds, "pairs": pairs, "models": models,
                                    "questions": {task: item["question"] for task, item in PROFILES.items()}})
                elif url.path == "/api/export":
                    with store.connect() as db:
                        data = {table: [dict(r) for r in db.execute("SELECT * FROM " + table)]
                                for table in ("rounds", "trajectories", "pairs", "votes", "models", "text_comments")}
                    self.send_json(data)
                elif url.path.startswith("/media/"):
                    trajectory_id = url.path[len("/media/"):]
                    with store.connect() as db:
                        row = db.execute("SELECT video FROM trajectories WHERE id=?",
                                         (trajectory_id,)).fetchone()
                    if row is None:
                        raise ValueError("Video not found")
                    file_path = (store.root / row["video"]).resolve()
                    if store.root not in file_path.parents:
                        raise ValueError("Invalid video path")
                    self.send_file(file_path)
                else:
                    self.send_error(404)
            except (ValueError, FileNotFoundError) as exc:
                self.send_json({"error": str(exc)}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_file(self, path):
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            range_header = self.headers.get("Range", "")
            if range_header.startswith("bytes="):
                first, last = range_header[6:].split("-", 1)
                start = int(first) if first else max(0, size - int(last))
                end = min(int(last), size - 1) if first and last else size - 1
                status = 206
            if start > end or start < 0:
                self.send_error(416)
                return
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = stream.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_POST(self):
            # JSON plus a custom header prevents cross-site form submissions.
            if self.headers.get("X-Preference-UI") != "1":
                self.send_json({"error": "Use the preference interface"}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 16384:
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(length))
                if self.path == "/api/vote":
                    store.vote(int(body["pair_id"]), body["annotator"],
                               body["choice"], body.get("comment", ""))
                    self.send_json({"saved": True})
                elif self.path == "/api/text":
                    store.save_text(body["round_id"], body["annotator"], body["comment"])
                    self.send_json({"saved": True})
                elif self.path == "/api/finish":
                    winner = store.finish_round(body["round_id"])
                    self.send_json({"winner": winner})
                else:
                    self.send_error(404)
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json({"error": str(exc)}, 400)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(Store(args.data)))
    print(f"Preference interface http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
