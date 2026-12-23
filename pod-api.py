"""Authenticated, single-GPU Pod adapter for the unchanged serverless handler.

Test API, not a full RunPod control-plane replacement. Pending jobs and results
are ephemeral; one process owns the ComfyUI queue. Never expose without TLS.
"""
import asyncio
import hmac
import json
import os
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

MAX_BODY = 64 * 1024 * 1024
MAX_JOBS = 64
RESULT_TTL = 3600
SYNC_WAIT = 55

class Jobs:
    def __init__(self, process, directory):
        self.process = process
        self.directory = Path(directory)
        self.lock = threading.Lock()
        self.jobs = {}
        self.pending = queue.Queue()
        self.fatal = False
        threading.Thread(target=self.worker, daemon=True).start()

    def prune(self):
        for key, job in list(self.jobs.items()):
            if job.get("ended") and time.time() - job["ended"] > RESULT_TTL:
                (self.directory / key).unlink(missing_ok=True)
                del self.jobs[key]

    def submit(self, payload):
        with self.lock:
            self.prune()
            if self.fatal:
                return None
            if len(self.jobs) >= MAX_JOBS:
                completed = [(job["ended"], key) for key, job in self.jobs.items()
                             if job.get("ended")]
                if not completed:
                    return None
                _, oldest = min(completed)
                (self.directory / oldest).unlink(missing_ok=True)
                del self.jobs[oldest]
            key = str(uuid.uuid4())
            self.jobs[key] = {"id": key, "status": "IN_QUEUE", "created": time.monotonic(),
                              "event": threading.Event()}
            self.pending.put((key, payload))
            return key

    def status(self, key):
        with self.lock:
            self.prune()
            job = self.jobs.get(key)
            if job is None:
                return None
            if job.get("ended"):
                return json.loads((self.directory / key).read_text())
            return {k: v for k, v in job.items() if k in ("id", "status", "delayTime", "error")}

    def wait(self, key):
        with self.lock:
            event = self.jobs[key]["event"]
        event.wait(SYNC_WAIT)
        return self.status(key)

    def worker(self):
        while True:
            key, payload = self.pending.get()
            now = time.monotonic()
            with self.lock:
                job = self.jobs[key]
                job.update(status="IN_PROGRESS", delayTime=round((now-job["created"])*1000))
                fatal = self.fatal
            result = {"id": key, "delayTime": job["delayTime"]}
            try:
                if fatal:
                    raise RuntimeError("Pod requires restart after a generation timeout")
                output = asyncio.run(self.process({**payload, "id": key}))
                result.update(status="COMPLETED", output=output)
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    # Do not let another job overlap a possibly still-running
                    # ComfyUI prompt; operator must restart this test Pod.
                    with self.lock:
                        self.fatal = True
                result.update(status="FAILED", error=str(exc)[:2000])
            result["executionTime"] = round((time.monotonic()-now)*1000)
            try:
                (self.directory / key).write_text(json.dumps(result))
                with self.lock:
                    job.update(status=result["status"], ended=time.time())
            except OSError:
                # A full container disk must not leave the queue hanging.
                with self.lock:
                    job.update(status="FAILED", error="Cannot store job result: check disk space")
                    self.fatal = True
            finally:
                job["event"].set()
                self.pending.task_done()

def make_http(jobs, token, health):
    class API(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send_json(self, code, payload):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def authorized(self):
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode(),
                                       ("Bearer " + token).encode()):
                self.send_json(401, {"error": "Unauthorized"})
                return False
            return True

        def route(self):
            parts = urlsplit(self.path).path.strip("/").split("/")
            # Allow the usual RunPod URL shape, with arbitrary endpoint slug.
            if parts[:1] == ["v2"] and len(parts) >= 3:
                parts = parts[2:]
            return parts

        def do_GET(self):
            if not self.authorized():
                return
            parts = self.route()
            if parts == ["health"]:
                data = health()
                data["requires_restart"] = jobs.fatal
                self.send_json(200, data)
            elif len(parts) == 2 and parts[0] == "status":
                result = jobs.status(parts[1])
                self.send_json(200 if result else 404, result or {"error": "Unknown job"})
            else:
                self.send_json(404, {"error": "Unknown route"})

        def do_POST(self):
            if not self.authorized():
                return
            parts = self.route()
            if parts not in (["run"], ["runsync"]):
                self.send_json(404, {"error": "Unknown route"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY:
                    self.send_json(413, {"error": "Invalid request size"})
                    return
                self.connection.settimeout(30)
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict) or not isinstance(payload.get("input"), dict):
                    raise ValueError("Expected input object")
                # Only allow fields recognized by the shared handler; do not
                # let callers supply job IDs or override server metadata.
                payload = {k: v for k, v in payload.items() if k in ("input", "s3Config")}
            except (ValueError, OSError):
                self.send_json(400, {"error": "Invalid JSON request"})
                return
            key = jobs.submit(payload)
            if key is None:
                self.send_json(503, {"error": "Queue full or Pod requires restart"})
                return
            result = jobs.wait(key) if parts == ["runsync"] else {"id": key, "status": "IN_QUEUE"}
            self.send_json(200, result)

    return API

def main():
    token = os.environ.get("POD_API_TOKEN", "")
    if len(token) < 32:
        raise SystemExit("POD_API_TOKEN must have at least 32 characters")
    import handler
    threading.Thread(target=handler._boot_in_bg, daemon=True).start()
    def health():
        return asyncio.run(handler.handler({"input": {"action": "health"}}))
    with TemporaryDirectory(prefix="langusta-pod-jobs-") as directory:
        jobs = Jobs(handler.handler, directory)
        api = make_http(jobs, token, health)
        with ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("POD_PORT", "8000"))), api) as server:
            print("[pod-api] listening; one job at a time", flush=True)
            server.serve_forever()

if __name__ == "__main__":
    main()
