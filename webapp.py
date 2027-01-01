"""Local web interface for the existing simulated robot."""

import argparse
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlparse

import numpy as np

from brain.pathfinder import find_route
from brain.planner import load_arena, plan_text
from core import config as C
from core.policy import Policy
from core.safety import safety_filter
from nlp.intent_model import IntentModel
from sim.env import BatchEnv

ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
MODEL_ROOT = ROOT / "models"
MAX_COMMAND_LENGTH = 500
TRAIL_LIMIT = 500
LOGGER = logging.getLogger(__name__)


class RobotApp:
    def __init__(self, seed=None):
        self.arena = load_arena(ROOT / "arena.json")
        self.policy = Policy.load(MODEL_ROOT / "nav_policy.npz")
        self.nlu = IntentModel.load(MODEL_ROOT / "intent_model.npz")
        self.rng = np.random.default_rng(seed)
        self.env = BatchEnv(1)
        scenario = {
            "segments": self.arena["segments"],
            "start": np.array(self.arena["home"], float),
            "goal": np.array(self.arena["home"][:2], float),
        }
        self.obs = self.env.reset([scenario], self.rng, randomize=True)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker = None
        self.status = "idle"
        self.intent = None
        self.confidence = None
        self.command = ""
        self.message = "Ready. Try a command or choose a suggestion."
        self.current_goal = None
        self.trail = [self.env.pose[0, :2].tolist()]
        self.results = []

    def snapshot(self):
        with self.lock:
            pose = self.env.pose[0].copy()
            estimated = self.env.est_pose[0].copy()
            goal = self.env.goal[0].copy()
            rays = self.env.last_rays[0].copy()
            return {
                "status": self.status,
                "intent": self.intent,
                "confidence": self.confidence,
                "command": self.command,
                "message": self.message,
                "current_goal": self.current_goal,
                "ray_max": C.RAY_MAX,
                "pose": pose.tolist(),
                "estimated_pose": estimated.tolist(),
                "goal": goal.tolist() if self.current_goal else None,
                "rays": rays.tolist(),
                "trail": self.trail[-TRAIL_LIMIT:],
                "results": list(self.results[-8:]),
                "arena": {
                    "size": self.arena["size"],
                    "home": self.arena["home"],
                    "targets": self.arena["targets"],
                    "boxes": self.arena["boxes"],
                },
            }

    def submit(self, text):
        text = text.strip()
        if not text:
            raise ValueError("Type a command first.")
        if len(text) > MAX_COMMAND_LENGTH:
            raise ValueError(
                f"Commands must be {MAX_COMMAND_LENGTH} characters or fewer."
            )

        with self.lock:
            parsed, goals, message = plan_text(self.nlu, text, self.arena, self.rng)
            busy = self.status in {"running", "stopping"} or (
                self.worker is not None and self.worker.is_alive()
            )
            if busy and parsed["intent"] == "STOP":
                self.command = text
                self.intent = parsed["intent"]
                self.confidence = parsed["confidence"]
                self.stop_event.set()
                self.status = "stopping"
                self.message = "Stopping the simulation…"
                return
            if busy:
                raise RuntimeError(
                    "The robot is busy. Stop the current run before sending another command."
                )
            self.command = text
            self.intent = parsed["intent"]
            self.confidence = parsed["confidence"]
            self.message = message
            self.current_goal = None
            if parsed["intent"] == "STOP":
                self.stop_event.set()
                self.status = "stopped"
                self.results.append({"label": "Command", "result": "Stopped"})
                return
            if not goals:
                self.status = "idle"
                return
            self.stop_event.clear()
            self.status = "running"
            self.results = []
            self.worker = threading.Thread(
                target=self._run_goals,
                args=(goals,),
                name="robot-simulation",
                daemon=True,
            )
            self.worker.start()

    def stop(self):
        with self.lock:
            if self.status in {"running", "stopping"}:
                self.stop_event.set()
                self.status = "stopping"
                self.message = "Stopping the simulation…"
                return
            self.status = "stopped"
            self.current_goal = None
            self.message = "Robot stopped."

    def reset(self):
        with self.lock:
            if self.status in {"running", "stopping"} or (
                self.worker is not None and self.worker.is_alive()
            ):
                raise RuntimeError("Stop the robot before starting a new run.")
            scenario = {
                "segments": self.arena["segments"],
                "start": np.array(self.arena["home"], float),
                "goal": np.array(self.arena["home"][:2], float),
            }
            self.obs = self.env.reset([scenario], self.rng, randomize=True)
            self.status = "idle"
            self.intent = None
            self.confidence = None
            self.command = ""
            self.message = "Simulation reset. Ready for a new command."
            self.current_goal = None
            self.trail = [self.env.pose[0, :2].tolist()]
            self.results = []
            self.stop_event.clear()

    def _run_goals(self, goals):
        try:
            for label, destination in goals:
                if self.stop_event.is_set():
                    break
                route = find_route(self.arena, self.env.est_pose[0, :2], destination)
                if not route:
                    result = "unreachable (no safe route)"
                    with self.lock:
                        self.results.append({"label": label, "result": result})
                    break
                result = "reached"
                for waypoint in route:
                    if self.stop_event.is_set():
                        break
                    with self.lock:
                        self.current_goal = {"label": label, "position": list(waypoint)}
                        self.env.set_goal(np.array(waypoint, float))
                        self.obs = self.env.observe()

                    crashed = False
                    timed_out = False
                    for _ in range(C.MAX_STEPS):
                        if self.stop_event.is_set():
                            break
                        with self.lock:
                            action = safety_filter(
                                self.env.last_rays, self.policy.act(self.obs)
                            )
                            self.obs, _, done = self.env.step(action)
                            self.trail.append(self.env.pose[0, :2].tolist())
                            crashed = bool(self.env.crashed[0])
                            timed_out = self.env.steps >= C.MAX_STEPS
                        if crashed:
                            result = "crashed"
                            break
                        if done[0]:
                            break
                        time.sleep(C.DT)

                    if crashed:
                        result = "crashed"
                        break
                    if timed_out:
                        result = "timed out"
                        break
                    if self.stop_event.is_set():
                        break

                with self.lock:
                    if not self.stop_event.is_set():
                        if result == "reached":
                            distance = np.linalg.norm(
                                np.asarray(destination) - self.env.pose[0, :2]
                            )
                            if self.env.success[0]:
                                result = (
                                    f"reached ({distance * 100:.0f} cm from target)"
                                )
                            else:
                                result = f"stopped short ({distance * 100:.0f} cm from target)"
                        self.results.append({"label": label, "result": result})
                if result in {"crashed", "timed out"} or result.startswith(
                    ("stopped short", "unreachable")
                ):
                    break

            with self.lock:
                if self.stop_event.is_set():
                    self.status = "stopped"
                    self.message = "Robot stopped."
                elif any(
                    item["result"] in {"crashed", "timed out"}
                    or item["result"].startswith(("stopped short", "unreachable"))
                    for item in self.results
                ):
                    self.status = "error"
                    self.message = "The simulation did not finish safely. Reset and try another route."
                else:
                    self.status = "complete"
                    self.message = "Command complete."
                self.current_goal = None
        except Exception as exc:
            LOGGER.exception("Robot simulation worker failed.")
            with self.lock:
                self.status = "error"
                self.message = f"Simulation error: {exc}"
                self.current_goal = None

    def shutdown(self):
        self.stop()
        worker = self.worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2)


class RequestHandler(BaseHTTPRequestHandler):
    app = None
    server_version = "SaySimShip/1.0"
    sys_version = ""
    static_files: ClassVar[dict[str, tuple[str, str]]] = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/styles.css": ("styles.css", "text/css; charset=utf-8"),
        "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    }

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            self._send_json(200, {"status": "ok"})
            return
        if path == "/api/status":
            self._send_json(200, self.app.snapshot())
            return
        asset = self.static_files.get(path)
        if asset:
            filename, content_type = asset
            try:
                content = (WEB_ROOT / filename).read_bytes()
            except OSError as exc:
                self._send_error(
                    500, "asset_unavailable", f"Unable to load frontend asset: {exc}"
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)
            return
        self._send_error(404, "not_found", "Not found.")

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in {"/api/command", "/api/stop", "/api/reset"}:
            self._send_error(404, "not_found", "Not found.")
            return
        if path == "/api/stop":
            self.app.stop()
            self._send_json(200, self.app.snapshot())
            return
        if path == "/api/reset":
            try:
                self.app.reset()
            except RuntimeError as exc:
                self._send_error(409, "robot_busy", str(exc))
                return
            self._send_json(200, self.app.snapshot())
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 4096:
                raise ValueError("Request body must be between 1 and 4096 bytes.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or not isinstance(
                payload.get("command"), str
            ):
                raise TypeError("Send a JSON object with a string 'command' field.")
            self.app.submit(payload["command"])
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError) as exc:
            self._send_error(400, "invalid_request", str(exc))
            return
        except RuntimeError as exc:
            self._send_error(409, "robot_busy", str(exc))
            return
        self._send_json(202, self.app.snapshot())

    def _send_error(self, code, error_code, message):
        self._send_json(code, {"code": error_code, "error": message})

    def _send_json(self, code, payload):
        content = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format, *args):
        return

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(
        description="Run the Say it, Sim it, Ship it web simulator."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address; non-loopback hosts expose controls to the network",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    app = RobotApp()
    handler = type("AppRequestHandler", (RequestHandler,), {"app": app})
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Open http://{args.host}:{args.port} in your browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web simulator.")
    finally:
        app.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
