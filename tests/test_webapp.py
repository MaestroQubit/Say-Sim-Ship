import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from webapp import RequestHandler, RobotApp


class WebAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = RobotApp(seed=7)
        handler = type("TestRequestHandler", (RequestHandler,), {"app": cls.app})
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.app.stop()
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def post_json(self, path, payload):
        request = Request(
            self.base_url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urlopen(request)

    def test_serves_frontend_and_status(self):
        with urlopen(self.base_url + "/") as response:
            self.assertEqual(response.status, 200)
            self.assertIn(b"Tell it what to do", response.read())
        with urlopen(self.base_url + "/api/status") as response:
            status = json.load(response)
        self.assertEqual(status["status"], "idle")
        self.assertEqual(len(status["rays"]), 7)
        self.assertEqual(status["ray_max"], 1.5)
        self.assertEqual(set(status["arena"]["targets"]), {"red", "blue", "green"})
        with urlopen(self.base_url + "/api/health") as response:
            self.assertEqual(json.load(response), {"status": "ok"})

    def test_rejects_empty_command(self):
        with self.assertRaises(HTTPError) as context:
            self.post_json("/api/command", {"command": " "})
        self.assertEqual(context.exception.code, 400)
        context.exception.close()

    def test_stop_command_updates_status(self):
        with self.post_json("/api/command", {"command": "stop"}):
            pass
        self.assertEqual(self.app.snapshot()["status"], "stopped")

    def test_stop_command_interrupts_running_simulation(self):
        self.app.submit("go to the red box")
        with self.post_json("/api/command", {"command": "stop"}):
            pass
        self.app.worker.join(timeout=3)
        self.assertFalse(self.app.worker.is_alive())
        self.assertEqual(self.app.snapshot()["status"], "stopped")

    def test_stop_interrupts_running_simulation(self):
        self.app.submit("go to the red box")
        self.app.stop()
        self.app.worker.join(timeout=3)
        self.assertFalse(self.app.worker.is_alive())
        self.assertEqual(self.app.snapshot()["status"], "stopped")

    def test_unreachable_route_is_an_error_not_success(self):
        self.app.reset()
        with patch("webapp.find_route", return_value=[]):
            self.app._run_goals([("red", [2.6, 2.6])])
        self.assertEqual(self.app.snapshot()["status"], "error")
        self.assertIn("unreachable", self.app.snapshot()["results"][0]["result"])

    def test_rejects_oversized_command_payload(self):
        request = Request(
            self.base_url + "/api/command",
            data=b" " * 4097,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as context:
            urlopen(request)
        self.assertEqual(context.exception.code, 400)
        self.assertEqual(json.load(context.exception)["code"], "invalid_request")
        context.exception.close()

    def test_security_headers_are_present(self):
        with urlopen(self.base_url + "/") as response:
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
            self.assertIn(
                "default-src 'self'", response.headers["Content-Security-Policy"]
            )

    def test_reset_restores_home(self):
        with self.post_json("/api/reset", {}):
            pass
        status = self.app.snapshot()
        self.assertEqual(status["status"], "idle")
        self.assertEqual(status["pose"][:2], status["arena"]["home"][:2])


if __name__ == "__main__":
    unittest.main()
