"""SQLite-backed versioned request and correction API, with transactional replay."""

from contextlib import contextmanager
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import base64, hashlib, io, json, os, sqlite3, uuid
from PIL import Image
from data import RES, STORE, write


class Conflict(Exception):
    pass


class VersionConflict(Conflict):
    pass


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()


class Ledger:
    def __init__(self, path):
        self.path = str(path)
        with self.db() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(
                "CREATE TABLE IF NOT EXISTS bundles(id TEXT PRIMARY KEY,body TEXT); CREATE TABLE IF NOT EXISTS config(key TEXT PRIMARY KEY,value TEXT); CREATE TABLE IF NOT EXISTS events(key TEXT PRIMARY KEY,payload_hash TEXT,body TEXT); CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY,version TEXT,rev INTEGER);"
            )

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            yield db
        finally:
            db.close()

    def publish(self, b):
        if b["calibrator_for"] != b["model"] or b["router_for"] != b["model"]:
            raise VersionConflict("mismatched model components")
        with self.db() as db:
            db.execute("INSERT OR IGNORE INTO bundles VALUES (?,?)", (sha(b), canon(b)))
        return sha(b)

    def activate(self, version):
        with self.db() as db:
            if not db.execute("SELECT 1 FROM bundles WHERE id=?", (version,)).fetchone():
                raise KeyError(version)
            db.execute("INSERT OR REPLACE INTO config VALUES ('active',?)", (version,))

    def request(self, key, payload, predict, hook=None):
        digest = sha(payload)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                hit = db.execute(
                    "SELECT payload_hash,body FROM events WHERE key=?", (key,)
                ).fetchone()
                if hit:
                    if digest != hit[0]:
                        raise Conflict("key reused with different payload")
                    db.execute("COMMIT")
                    return json.loads(hit[1])
                ver = db.execute("SELECT value FROM config WHERE key='active'").fetchone()[0]
                kind = payload.get("op", "predict")
                if kind == "predict":
                    immutable = json.loads(
                        db.execute("SELECT body FROM bundles WHERE id=?", (ver,)).fetchone()[0]
                    )
                    if "image_b64" in payload:
                        try:
                            with Image.open(
                                io.BytesIO(base64.b64decode(payload["image_b64"], validate=True))
                            ) as image:
                                image.verify()
                        except Exception as e:
                            raise ValueError("malformed image") from e
                    out = {
                        "id": key,
                        "bundle": ver,
                        "revision": 0,
                        "prediction": predict(payload, immutable),
                    }
                    db.execute("INSERT INTO predictions VALUES (?,?,?)", (key, ver, 0))
                elif kind == "correct":
                    state = db.execute(
                        "SELECT version,rev FROM predictions WHERE id=?", (payload["prediction"],)
                    ).fetchone()
                    if (
                        not state
                        or state != (payload["bundle"], payload["revision"])
                        or state[0] != ver
                    ):
                        raise VersionConflict("stale correction")
                    db.execute(
                        "UPDATE predictions SET rev=rev+1 WHERE id=?", (payload["prediction"],)
                    )
                    out = {
                        "id": payload["prediction"],
                        "bundle": ver,
                        "revision": state[1] + 1,
                        "field": payload["field"],
                        "value": payload["value"],
                    }
                else:
                    raise ValueError("operation")
                db.execute("INSERT INTO events VALUES (?,?,?)", (key, digest, canon(out)))
                if hook == "before_commit":
                    raise InterruptedError("before write commit")
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        if hook == "after_commit":
            raise InterruptedError("after commit before response")
        return out


def api(ledger, predict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path not in ["/v1/predict", "/v1/correct", "/predict"]:
                    raise ValueError("path")
                body = ledger.request(self.headers["Idempotency-Key"], data, predict)
                code = 200
            except Conflict as e:
                body = {"error": str(e)}
                code = 409
            except (ValueError, KeyError, TypeError) as e:
                body = {"error": str(e)}
                code = 400
            enc = canon(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(enc)))
            self.end_headers()
            self.wfile.write(enc)

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def test_service():
    import tempfile, urllib.request, urllib.error
    from concurrent.futures import ThreadPoolExecutor
    from data import read, load_document
    from fields import slots, heuristic

    reg = read(STORE / "registry.json")
    m = next(q for q in reg.values() if q["role"] == "dev")

    def predict(req, b):
        d = load_document(req["id"])
        return heuristic(d, slots(d))

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "service.db"
        l = Ledger(p)
        results = {}
        v = {
            "model": "fixed_ocr_anchor",
            "calibrator_for": "fixed_ocr_anchor",
            "router_for": "fixed_ocr_anchor",
            "normalizer": "NFC",
            "reader": "tesseract-eng-psm6",
            "caps": [1, 1],
        }
        v0 = l.publish(v)
        v1 = l.publish({**v, "release": 2})
        l.activate(v0)
        d = {"id": m["id"]}
        offline = predict(d, v)
        server = api(l, predict)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def post(key, body, path="/v1/predict"):
            req = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}" + path,
                data=canon(body).encode(),
                headers={"Content-Type": "application/json", "Idempotency-Key": key},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.load(r)
            except urllib.error.HTTPError as err:
                return err.code, json.load(err)

        try:
            st, first = post("one", d)
            results["offline_service_parity"] = st == 200 and first["prediction"] == offline
            with ThreadPoolExecutor(4) as ex:
                dup = list(ex.map(lambda _: post("one", d), range(8)))
            results["concurrent_duplicate_prediction"] = all(r == (200, first) for r in dup)
            results["same_key_changed_payload"] = post("one", {**d, "tag": 1})[0] == 409
            results["malformed_image"] = post("bad", {**d, "image_b64": "broken"})[0] == 400
            corr = {
                "op": "correct",
                "prediction": "one",
                "bundle": v0,
                "revision": 0,
                "field": "contract_num",
                "value": "checked",
            }
            c = post("correct", corr, "/v1/correct")
            results["duplicate_correction"] = (
                c[0] == 200 and post("correct", corr, "/v1/correct") == c
            )
            results["stale_correction"] = post("stale", corr, "/v1/correct")[0] == 409
            for timing in ["before_commit", "after_commit"]:
                try:
                    l.request(timing, d, predict, timing)
                except InterruptedError:
                    pass
                with l.db() as db:
                    exists = bool(
                        db.execute("SELECT 1 FROM events WHERE key=?", (timing,)).fetchone()
                    )
                results[timing] = (
                    exists == (timing == "after_commit")
                    and Ledger(p).request(timing, d, predict)["prediction"] == offline
                )
            results["restart"] = Ledger(p).request("one", d, predict) == first
            try:
                l.publish({**v, "calibrator_for": "other"})
                results["wrong_calibrator_rejected"] = False
            except VersionConflict:
                results["wrong_calibrator_rejected"] = True
            l.activate(v1)
            l.activate(v0)
            results["rollback"] = post("rolled", d)[1]["bundle"] == v0
            results["old_client"] = post("legacy", d, "/predict")[1]["prediction"] == offline
        finally:
            server.shutdown()
            server.server_close()
    assert all(results.values()), results
    write(
        RES / "service_fault_tests_anchor.json",
        {
            "results": results,
            "predictor": "real fixed-OCR schema-anchor baseline on one development document",
            "full_neural_bundle_parity": "requires fitted bundle",
        },
    )
    print(results)


if __name__ == "__main__":
    test_service()
