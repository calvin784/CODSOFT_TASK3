"""Web interface. Run `python app.py`, then open http://localhost:8002"""
import base64
import binascii
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from faces.dataset import Dataset, plan
from faces.detect import DETECTORS, decode
from faces.engine import Engine, Recent, Tracker
from faces.recognise import SAME, THRESHOLD

ROOT = Path(__file__).parent
WEB = ROOT / "web"
SAMPLES = {"/samples/group.jpg": "image/jpeg", "/samples/video.webm": "video/webm", "/samples/dataset.zip": "application/zip"}
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml"}
LIMIT = 20_000_000


class Api:
    def __init__(self, engine):
        self.engine, self.streams, self.datasets = engine, Recent(8), Recent(2)
        self.lock = threading.Lock()

    def tracker(self, stream):
        """One tracker per camera or video being watched. Old ones are forgotten."""
        if stream is None:
            return None
        if not isinstance(stream, str) or len(stream) > 40:
            raise ValueError("Invalid stream.")
        tracker = self.streams.get(stream) or Tracker()
        self.streams.put(stream, tracker)
        return tracker

    def dataset(self, action, request):
        """A data set is built up photo by photo, reviewed (by the app and by hand), then saved."""
        if action == "plan":
            return plan(request.get("paths"), request.get("by", "auto"), request.get("limit", 20))
        key = request.get("dataset")
        if not isinstance(key, str) or not 1 <= len(key) <= 40:
            raise ValueError("Bad request.")
        if action == "add":
            with self.lock:
                dataset = self.datasets.get(key) or Dataset()
                self.datasets.put(key, dataset)
            faces = self.engine.read(photo(request, "image"))
            number = dataset.add(request.get("file"), request.get("name"), request.get("test"), faces)
            return {"photo": number, "faces": [f["thumb"] for f in faces]}
        dataset = self.datasets.get(key)
        if dataset is None:
            raise ValueError("That data set is no longer open. Choose it again.")
        if action == "choose":
            dataset.choose(request.get("photo"), request.get("choice"), request.get("name"))
        elif action == "rename":
            dataset.rename(request.get("name"), request.get("to"))
        elif action == "save":
            skip = request.get("skip") or []
            if not isinstance(skip, list):
                raise ValueError("Bad request.")
            return {"result": self.engine.learn(dataset, [s for s in skip if isinstance(s, str)])}
        elif action != "review":
            raise ValueError("Unknown action.")
        return dataset.review(self.engine.people)

    def respond(self, path, request):
        if not isinstance(request, dict):
            raise ValueError("Bad request.")
        engine, people = self.engine, self.engine.people
        threshold = request.get("threshold", THRESHOLD)
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold.")
        attributes = request.get("attributes") is True
        if path == "/api/analyse":
            return engine.analyse(decode(photo(request, "image")), request.get("detector", "yunet"), threshold,
                                  request.get("recognise") is not False, self.tracker(request.get("stream")), attributes)
        if path == "/api/manual":
            return {"face": engine.manual(request.get("image_id"), request.get("box"), threshold, attributes)}
        if path == "/api/attributes":
            return {"attributes": self.engine.describe(request.get("id"))}
        if path == "/api/compare":
            return engine.compare(photo(request, "first"), photo(request, "second"), request.get("threshold", SAME))
        if path == "/api/cluster":
            return engine.cluster(request.get("face_ids"), threshold)
        if path == "/api/space":
            ids = request.get("face_ids") or []
            return engine.space(ids if isinstance(ids, list) else [])
        if path.startswith("/api/dataset/"):
            return self.dataset(path.rsplit("/", 1)[1], request)
        if path == "/api/people/get":
            return people.get(request.get("id"))
        reply = {}
        if path == "/api/people/add":
            engine.enrol(request.get("name"), photo(request, "image"))
        elif path == "/api/people/add-faces":
            reply = engine.enrol_faces(request.get("name"), request.get("face_ids"))
        elif path == "/api/people/rename":
            people.rename(request.get("id"), request.get("name"))
        elif path == "/api/people/remove":
            people.remove(request.get("id"))
        elif path == "/api/people/remove-sample":
            people.remove_sample(request.get("id"), request.get("index"))
        elif path == "/api/people/undo":
            reply = {"removed": people.undo(request.get("batch"))}
        elif path == "/api/people/samples":
            files = sorted((ROOT / "samples/known").glob("*.jpg"))
            if not files:
                raise ValueError("The sample photos are missing. Create them with: python make_samples.py")
            for file in files:
                engine.enrol(file.stem, file.read_bytes())
        elif path != "/api/people":
            raise ValueError("Unknown action.")
        return {**reply, "people": people.list(), "threshold": THRESHOLD, "detectors": list(DETECTORS),
                "models": engine.attributes.available}


def photo(request, key):
    try:
        data = base64.b64decode(request.get(key), validate=True)
    except (TypeError, ValueError, binascii.Error):
        data = b""
    if not data:
        raise ValueError("Choose a photo first.")
    return data


def static(path):
    """The file to serve for a GET path, or None. Only files inside web/ and the two samples."""
    if path in SAMPLES:
        file = ROOT / path.lstrip("/")
        return (file, SAMPLES[path]) if file.exists() else None
    file = (WEB / (path.lstrip("/") or "index.html")).resolve()
    if WEB.resolve() not in file.parents or not file.is_file() or file.suffix not in TYPES:
        return None
    return file, TYPES[file.suffix] + "; charset=utf-8"


def make_handler(api, port):
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            found = static(self.path.split("?")[0]) if self.headers.get("Host") in hosts else None
            if not found:
                return self.send(404, b"Not found", "text/plain")
            self.send(200, found[0].read_bytes(), found[1])

        def do_POST(self):
            # Other websites must not be able to read or change saved faces: they cannot send
            # JSON here without the browser asking first, and this server never says yes.
            try:
                kind = self.headers.get("Content-Type", "").split(";")[0]
                if self.headers.get("Host") not in hosts or kind != "application/json":
                    raise ValueError("Bad request.")
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= LIMIT:
                    self.close_connection = True
                    raise ValueError("That photo is too large.")
                status, reply = 200, api.respond(self.path, json.loads(self.rfile.read(size)))
            except ValueError as error:
                status, reply = 400, {"error": str(error)}
            self.send(status, json.dumps(reply).encode(), "application/json")

        def log_message(self, *args):
            pass

    return Handler


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8002
    handler = make_handler(Api(Engine()), port)
    print(f"Face Detection and Recognition is running at http://localhost:{port}  (Ctrl+C to stop)", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
    except KeyboardInterrupt:
        pass
