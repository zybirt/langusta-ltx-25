import asyncio
import importlib.util
import json
import tempfile
import threading
import time
import unittest
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
from pathlib import Path

spec = importlib.util.spec_from_file_location("pod_api", Path(__file__).with_name("pod-api.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class TestAPI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.active = 0
        self.max_active = 0
        async def handler(job):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                await asyncio.sleep(.03)
                if job["input"].get("fail"):
                    raise ValueError("test failure")
                if job["input"].get("timeout"):
                    raise TimeoutError("test timeout")
                return {"outputs": [{"filename":"test.mp4","b64":"YWJj"}], "texts": {}}
            finally:
                self.active -= 1
        self.jobs = mod.Jobs(handler, self.temp.name)
        self.token = "x"*32
        self.server = ThreadingHTTPServer(("127.0.0.1",0), mod.make_http(
            self.jobs, self.token, lambda: {"comfyui":"ready"}))
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.temp.cleanup()

    def request(self, route, payload=None, auth=True):
        headers = {"Content-Type":"application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + self.token
        req = urllib.request.Request(self.base+route,
                data=json.dumps(payload).encode() if payload is not None else None,
                headers=headers)
        with urllib.request.urlopen(req,timeout=5) as res:
            return json.load(res)
    def test_auth(self):
        with self.assertRaises(urllib.error.HTTPError) as err:
            self.request("/health",auth=False)
        self.assertEqual(err.exception.code,401)
        self.assertEqual(self.request("/health")["comfyui"],"ready")
    def test_serial_and_poll(self):
        ids = [self.request("/v2/test/run", {"input":{}})["id"] for _ in range(4)]
        for key in ids:
            self.assertEqual(self.jobs.wait(key)["status"],"COMPLETED")
            self.assertEqual(self.request("/status/"+key)["output"]["outputs"][0]["b64"],"YWJj")
        self.assertEqual(self.max_active,1)
    def test_sync_and_failure(self):
        self.assertEqual(self.request("/runsync", {"input":{}})["status"],"COMPLETED")
        self.assertEqual(self.request("/runsync", {"input":{"fail":True}})["status"],"FAILED")
    def test_timeout(self):
        self.assertEqual(self.request("/runsync", {"input":{"timeout":True}})["status"],"FAILED")
        self.assertTrue(self.request("/health")["requires_restart"])
        with self.assertRaises(urllib.error.HTTPError) as err:
            self.request("/run", {"input":{}})
        self.assertEqual(err.exception.code,503)
    def test_bad_input(self):
        with self.assertRaises(urllib.error.HTTPError) as err:
            self.request("/run", {"input":[]})
        self.assertEqual(err.exception.code,400)

if __name__ == "__main__":
    unittest.main()
