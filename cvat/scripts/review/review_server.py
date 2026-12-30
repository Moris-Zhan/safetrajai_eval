#!/usr/bin/env python3
"""Token-protected local server for the train-label review page (finetune-plan.md section 4.4): the on-disk
replacement of the claude.ai artifact, so frames never leave this machine and the sync runs here, without Claude.

Serves cvat/scripts/review/train_pilot_artifact.html at /, plus data.json and img/ from cvat/outputs/review/<round>/artifact/
(written by sync_train_pilot_review.py build-data). The page's database calls go to
    GET /api/db/<collection>            -> [{"id", "data"}]
    PUT /api/db/<collection>/<id>       <- JSON document
stored as cvat/outputs/review/<round>/db/<collection>/<id>.json (collections answers, overlaps, sync; atomic writes).
PUT /api/db/sync/request (the page's "這批完成，請同步" button) dumps the db to db_dump_<UTC>.json and runs
cvat/scripts/review/sync_train_pilot.sh with REVIEW_ROUND=<round> in the background (one at a time; log sync_<UTC>.log);
GET /api/sync reports its state. GET /api/suggest/<frame id>?mode=auto|manual returns suggestions copied from the
reviewed frames of the same sequence (cvat/scripts/review/propagate_labels.py): auto = boxes to add when a frame is opened
for the first time plus how each model box was labelled at the same place before; manual = every change of the
nearest reviewed frame (the page's P key). Every request needs the access token (?token= once, then a cookie), shared with the
other review servers (cvat/outputs/review/server_token).

    /mnt/moris/miniconda3/envs/track_eval/bin/python cvat/scripts/review/review_server.py --round train_r2 [--host 127.0.0.1] [--port 8772]

Plain HTTP: use it only on a trusted network (VPN, SSH tunnel, kubectl port-forward, VS Code port forwarding).
"""
from __future__ import annotations

import argparse
import hmac
import importlib.util
import json
import os
import re
import socket
import subprocess
import threading
from datetime import datetime, timezone
from http import cookies
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from safetrajai.paths import PROJECT_ROOT
from safetrajai.picker.server import load_or_create_token, redact_token

PAGE = PROJECT_ROOT / "cvat" / "scripts" / "review" / "train_pilot_artifact.html"
SYNC_SCRIPT = PROJECT_ROOT / "cvat" / "scripts" / "review" / "sync_train_pilot.sh"
TOKEN_PATH = PROJECT_ROOT / "cvat" / "outputs" / "review" / "server_token"
COOKIE_NAME = "train_review_token"
COLLECTIONS = frozenset({"answers", "overlaps", "sync"})
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class DocStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.lock = threading.Lock()  # one writer at a time: concurrent saves of a frame share the .tmp name

    def _path(self, collection: str, doc_id: str | None = None) -> Path:
        if collection not in COLLECTIONS or (doc_id is not None and not SAFE_ID.match(doc_id)):
            raise ValueError(f"bad document path {collection}/{doc_id}")
        folder = self.root / collection
        return folder if doc_id is None else folder / f"{doc_id}.json"

    def put(self, collection: str, doc_id: str, data: Any) -> None:
        path = self._path(collection, doc_id)
        text = json.dumps(data, ensure_ascii=False)
        with self.lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)

    def list(self, collection: str) -> list[dict]:
        folder = self._path(collection)
        if not folder.exists():
            return []
        return [{"id": path.stem, "data": json.loads(path.read_text(encoding="utf-8"))}
                for path in sorted(folder.glob("*.json"))]


def build_dump(store: DocStore) -> dict:
    return {"answers": {d["id"]: d["data"] for d in store.list("answers")},
            "overlaps": {d["id"]: d["data"].get("choices", {}) for d in store.list("overlaps")}}


class SyncRunner:
    def __init__(self, store: DocStore, work_dir: Path, round_name: str) -> None:
        self.store, self.work_dir, self.round_name = store, work_dir, round_name
        self.lock = threading.Lock()
        self.state: dict = {"running": False}

    def start(self) -> bool:
        if not self.lock.acquire(blocking=False):
            return False
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _run(self) -> None:
        stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
        dump = self.work_dir / f"db_dump_{stamp}.json"
        log = self.work_dir / f"sync_{stamp}.log"
        self.state = {"running": True, "started": stamp, "log": log.name}
        try:
            dump.write_text(json.dumps(build_dump(self.store), ensure_ascii=False), encoding="utf-8")
            with log.open("w", encoding="utf-8") as handle:
                code = subprocess.run(["bash", str(SYNC_SCRIPT), str(dump)], cwd=PROJECT_ROOT, stdout=handle,
                                      stderr=subprocess.STDOUT,
                                      env={**os.environ, "REVIEW_ROUND": self.round_name}).returncode
        except OSError as error:
            code = -1
            log.write_text(str(error), encoding="utf-8")
        finally:
            tail = log.read_text(encoding="utf-8").splitlines()[-8:] if log.exists() else []
            self.state = {"running": False, "started": stamp, "exit": code, "log": log.name, "tail": tail}
            print(f"sync {stamp} exit {code}: " + " | ".join(tail[-3:]), flush=True)
            self.lock.release()


class Suggester:
    AUTO_SIMILARITY = 0.9
    MANUAL_SIMILARITY = 0.8
    MAX_SOURCES = 30

    def __init__(self, round_name: str, store: DocStore) -> None:
        spec = importlib.util.spec_from_file_location("propagate_labels", Path(__file__).with_name("propagate_labels.py"))
        self.prop = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.prop)
        self.round_name, self.store = round_name, store
        self.lock = threading.Lock()
        self.load_image = self.prop.image_loader()
        self.pilot = None if round_name == "train_pilot" else self.prop.pilot_frames()
        self.meta = self.prop._manifest(round_name)
        self.snapshot_name, self.snapshot, self.older = None, None, {}

    def _older(self, name: str) -> dict:
        if name not in self.older:
            self.older[name] = json.loads((self.prop.newest_snapshot(self.round_name).parent / name).read_text(encoding="utf-8"))
        return self.older[name]

    def suggest(self, frame_id: str, mode: str) -> dict | None:
        if mode not in ("auto", "manual"):
            raise ValueError(f"unknown mode {mode}")
        with self.lock:
            newest = self.prop.newest_snapshot(self.round_name)
            if newest.name != self.snapshot_name:
                self.snapshot_name, self.snapshot = newest.name, json.loads(newest.read_text(encoding="utf-8"))
            answers = {doc["id"]: doc["data"] for doc in self.store.list("answers")}
            frames = self.prop.round_frames(self.round_name, answers, self.snapshot, self.meta, self._older)
            target = next((f for f in frames if f"f{f['frame']}" == frame_id), None)
            if target is None:
                return None
            reviewed = [f for f in frames if f["final"] is not None] + (self.pilot or [])
            if mode == "manual":
                sources = self.prop.nearest_sources(target, reviewed, 1)
                result = self.prop.suggest(target, sources, self.load_image, self.MANUAL_SIMILARITY, include_ignore_adds=True)
                return {**result, "source": sources[0]["key"] if sources else None}
            sources = self.prop.nearest_sources(target, reviewed, self.MAX_SOURCES)
            result = self.prop.suggest(target, sources, self.load_image, self.AUTO_SIMILARITY, rules=("add",))
            return {**result, "history": self.prop.place_history(target, sources, self.load_image, self.AUTO_SIMILARITY)}


def make_handler(store: DocStore, artifact_dir: Path, sync: SyncRunner, token: str,
                 suggester: Suggester | None = None) -> type:
    if not token:
        raise ValueError("token must not be empty: the page serves CCTV frames")

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(artifact_dir), **kwargs)

        def _authorized(self) -> bool:
            jar = cookies.SimpleCookie(self.headers.get("Cookie", ""))
            presented = parse_qs(urlsplit(self.path).query).get("token", [])[:1]
            presented += [jar[COOKIE_NAME].value] if COOKIE_NAME in jar else []
            if any(hmac.compare_digest(v.encode("utf-8"), token.encode("utf-8")) for v in presented):
                return True
            self._json(401, {"error": "access token required: use the URL printed when the server started"})
            return False

        def _json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Robots-Tag", "noindex")
            self.send_header("Referrer-Policy", "no-referrer")
            super().end_headers()

        def do_GET(self) -> None:
            if not self._authorized():
                return
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                body = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Set-Cookie", f"{COOKIE_NAME}={token}; HttpOnly; SameSite=Strict; Path=/")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/ping":
                self._json(200, {"round": sync.round_name})
            elif path == "/api/sync":
                self._json(200, sync.state)
            elif path.startswith("/api/suggest/"):
                frame_id = path[len("/api/suggest/"):]
                mode = parse_qs(urlsplit(self.path).query).get("mode", ["auto"])[0]
                if suggester is None or not SAFE_ID.match(frame_id):
                    self._json(404, {"error": "not found"})
                    return
                try:
                    result = suggester.suggest(frame_id, mode)
                except ValueError as error:
                    self._json(400, {"error": str(error)})
                    return
                self._json(404, {"error": "unknown frame"}) if result is None else self._json(200, result)
            elif path.startswith("/api/db/"):
                try:
                    self._json(200, store.list(path[len("/api/db/"):]))
                except ValueError as error:
                    self._json(400, {"error": str(error)})
            elif path == "/data.json" or path.startswith("/img/"):
                self.path = path
                super().do_GET()
            else:
                self._json(404, {"error": "not found"})

        def do_HEAD(self) -> None:
            self._json(405, {"error": "method not allowed"})

        def do_PUT(self) -> None:
            if not self._authorized():
                return
            path = urlsplit(self.path).path
            parts = path[len("/api/db/"):].split("/")
            if not path.startswith("/api/db/") or len(parts) != 2:
                self._json(404, {"error": "not found"})
                return
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"null")
                store.put(parts[0], parts[1], data)
            except ValueError as error:  # includes json.JSONDecodeError
                self._json(400, {"error": str(error)})
                return
            started = sync.start() if parts == ["sync", "request"] else None
            self._json(200, {"ok": True, "sync_started": started})

        def log_message(self, format: str, *args: Any) -> None:
            line = f"{self.address_string()} - {format % args}"
            if "/img/" not in line and "/api/db/" not in line and "/api/suggest/" not in line:
                print(redact_token(line), flush=True)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", default=os.environ.get("REVIEW_ROUND", "train_pilot"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--token", default=None)
    args = parser.parse_args()
    work_dir = PROJECT_ROOT / "cvat" / "outputs" / "review" / args.round
    artifact_dir = work_dir / "artifact"
    if not (artifact_dir / "data.json").exists():
        raise SystemExit(f"{artifact_dir / 'data.json'} missing; run REVIEW_ROUND={args.round} "
                         "python cvat/scripts/review/sync_train_pilot_review.py build-data first")
    token = args.token or load_or_create_token(TOKEN_PATH)
    store = DocStore(work_dir / "db")
    server = ThreadingHTTPServer((args.host, args.port),
                                 make_handler(store, artifact_dir, SyncRunner(store, work_dir, args.round), token,
                                              Suggester(args.round, store)))
    server.daemon_threads = True
    print(f"train-label review {args.round} on {args.host}:{args.port}, db {store.root} (Ctrl+C to stop)", flush=True)
    print(f"URL (replace the host with one that reaches this machine): "
          f"http://{socket.gethostname()}:{args.port}/?token={token}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
